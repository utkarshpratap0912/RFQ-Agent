import os
from typing import Dict, Any, Annotated

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool, InjectedToolArg
from langgraph.prebuilt import InjectedState
from langgraph.types import Command, Send
from langchain_core.tools.base import InjectedToolCallId

from services.llm import LLMClient


@tool("compare_rfq2template_tool", return_direct=False, parse_docstring=True)
async def compare_rfq2template_tool(
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
    *,
    config: Annotated[RunnableConfig, InjectedToolArg],
) -> Dict[str, Any]:
    """
    Compare an RFQ document against an RFQ template and return a section-coverage table.

    This tool will:
      1. Read the RFQ file at `state["rfq_path"]` and the template file at
         `state["template_path"]` (or use hard-coded fallbacks if those keys
         are missing).
      2. Send both documents to the LLM, which:
           • extracts all level-1 – level-3 headings from the template  
           • normalises each title (trim, remove colons, collapse spaces)  
           • checks whether each template heading appears in the RFQ  
           • writes a one-sentence **Section Brief** for every heading  
           • outputs *only* a Markdown table
      3. Wrap the resulting table in a `ToolMessage` and update the LangGraph
         state with:
           • `comparison_table`  – the raw Markdown table  
           • `current_step`      – `"historical_compare_complete"`

    Args:
      No extra args—`tool_call_id`, `state`, and `config` are injected by LangGraph.

    Returns:
      Command(update={…}) with:
        - `messages`: [ToolMessage] wrapping the table
        - `comparison_table`: the table Markdown
        - `current_step`: "rfq2template comparison done"
    """

    # ── 1) Resolve file paths ────────────────────────────────────────────────
    rfq_path = r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Multi-Agent RFQ\agents\src\agents\rfq_agent\sample_rfq\sample_1.md"
    
    template_path = r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Multi-Agent RFQ\agents\src\agents\rfq_agent\templates\vertopal.com_rfq-template-government-model.json"
    

    if not rfq_path or not template_path:
        return {
            "historical_error": "❌ Both 'rfq_path' and 'template_path' must be provided."
        }

    for path, label in [(rfq_path, "RFQ"), (template_path, "Template")]:
        if not os.path.isfile(path):
            return {"historical_error": f"❌ {label} file not found: {path}"}

    # ── 2) Read file contents ────────────────────────────────────────────────
    try:
        with open(template_path, "r", encoding="utf-8") as tf:
            template_text = tf.read().strip()
        with open(rfq_path, "r", encoding="utf-8") as rf:
            rfq_text = rf.read().strip()
    except Exception as exc:
        return {"historical_error": f"❌ Failed to read files: {exc}"}

    # ── 3) Build prompt (single f-string pass) ───────────────────────────────
    rfq2template = f"""
You are an expert procurement assistant specialised in RFQ analysis.
Compare an RFQ Template (Document T) against a target RFQ (Document A).

**Document T (Template)**  – {os.path.basename(template_path)}
```markdown
{template_text}

**Document A (RFQ)** – {os.path.basename(rfq_path)}
```markdown
{rfq_text}
Tasks:

Extract all section headings (levels 1-3, lines starting with #, ##, ###) from the template.

Normalise titles (trim whitespace, remove trailing colons, collapse spaces).

For each template heading, determine if it appears in the RFQ.

Write a one-sentence Section Brief describing the section’s purpose.

Output only a Markdown table with columns:
| Section Title | Section Brief | Present in RFQ? |

Do not output any additional text.

Example:

| Section Title       | Section Brief                             | Present in RFQ? |
|---------------------|--------------------------------------------|-----------------|
| Introduction        | Overview of RFQ purpose and objectives     | Yes             |
| Evaluation Criteria | Metrics and weights for proposal scoring   | No              |
""".strip()


# ── 4) Call LLM ─────────────────────────────────────────────────────────
    llm = LLMClient()
    resp = await llm.run_prompt([SystemMessage(content=rfq2template)])
    msg = resp[0] if isinstance(resp, list) and resp else resp
    table_md = getattr(msg, "content", str(msg)).strip()

    # ── 5) Update LangGraph state ───────────────────────────────────────────
    return Command(
        update={
            "messages": [ToolMessage(content=table_md, tool_call_id=tool_call_id)],
            "current_step": "rfq2template complete",
        }
    )