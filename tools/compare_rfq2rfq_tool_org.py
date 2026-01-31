import os
from typing import Dict, Any, List, Annotated

from langchain_core.messages import SystemMessage, AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool, InjectedToolArg
from langgraph.prebuilt import InjectedState
from langgraph.types import Command, Send
from langchain_core.tools.base import InjectedToolCallId

from services.llm import LLMClient


@tool("compare_rfq2rfq_tool_2", return_direct=False, parse_docstring=True)
async def compare_rfq2rfq_tool_2(
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
    *,
    config: Annotated[RunnableConfig, InjectedToolArg],
) -> Dict[str, Any]:
    """
Compare two historical RFQ Markdown files and return a section-coverage table.

This tool will:
  1. Read any two `.md`, `.markdown`, or `.txt` files found in
     `state["sample_rfq_dir"]` (or a hard-coded fallback path).
  2. Send both documents to the LLM, which:
       • extracts all level-1 – level-3 headings  
       • normalises the titles (trim, dedupe spaces, remove colons)  
       • takes the union of headings (Doc A order first, then extras from Doc B)  
       • marks each heading as **Present in A?** / **Present in B?**  
       • writes a one-sentence brief for every section  
       • outputs *only* a properly-formatted Markdown table
  3. Wrap the resulting table in a `ToolMessage` and update the LangGraph
     state with:
       • `comparison_table`   – the raw Markdown table  
       • `current_step`       – `"historical_compare_complete"`

Args:
      No extra args—`tool_call_id`, `state`, and `config` are injected by LangGraph.

Returns:
  A `Command(update={ ... })` dict containing:
    - `messages`: [ToolMessage] wrapping the comparison table  
    - `comparison_table`: the table Markdown  
    - `current_step`: "rfq2rfq comparison done"
"""


    # ── 1) Locate sample RFQ directory ───────────────────────────────────────
    sample_dir = r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Multi-Agent RFQ\agents\src\agents\rfq_agent\sample_rfq"
    if not os.path.isdir(sample_dir):
        return {
            "historical_error": f"❌ Sample RFQ directory not found: {sample_dir}"
        }
        
    template_path = r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Multi-Agent RFQ\agents\src\agents\rfq_agent\templates\vertopal.com_rfq-template-government-model.json"
    

    if not template_path:
        return {
            "historical_error": "❌ Both 'rfq_path' and 'template_path' must be provided."
        }

    # ── 2) Read file contents ────────────────────────────────────────────────
    try:
        with open(template_path, "r", encoding="utf-8") as tf:
            template_text = tf.read().strip()
    except Exception as exc:
        return {"historical_error": f"❌ Failed to read files: {exc}"}

    candidates: List[str] = [
        os.path.join(sample_dir, fn)
        for fn in sorted(os.listdir(sample_dir))
        if fn.lower().endswith((".md", ".markdown", ".txt"))
    ]
    if len(candidates) < 2:
        return {
            "historical_error": (
                f"❌ Need at least two RFQ Markdown files in {sample_dir}, "
                f"found {len(candidates)}"
            )
        }

    path1, path2 = candidates[:2]

    # ── 2) Read both files ───────────────────────────────────────────────────
    try:
        with open(path1, "r", encoding="utf-8") as f1:
            text1 = f1.read().strip()
        with open(path2, "r", encoding="utf-8") as f2:
            text2 = f2.read().strip()
    except Exception as exc:
        return {"historical_error": f"❌ Failed to read RFQ files: {exc}"}

    # ── 3) Build prompt (keep f-string; variables already resolved) ──────────
    rfq2rfq = f"""
You are an expert procurement assistant specialised in RFQ analysis.
Compare **three** documents and return one coverage table.

Documents
---------
- **Template (T)** – `{os.path.basename(template_path)}`  
```markdown
{template_text}

- **RFQ A** – {os.path.basename(path1)}
```markdown
{text1}
- **RFQ B **– {os.path.basename(path2)}

```markdown
{text2}
Tasks
Extract Headings – collect all level-1 – level-3 headings (#, ##, ###) from every document.

Normalise Titles – trim whitespace, remove trailing colons, collapse multiple spaces.

Compute Union – list template headings first (in their original order), then any additional headings from RFQ A, then extras from RFQ B.

Mark Presence – for each heading, write Yes or No under:
• In Template?  • In {os.path.basename(path1)}?  • In {os.path.basename(path2)}?

Section Brief – one concise sentence (max ~15 words) describing what the section covers.

Output – return only the following, with no commentary before or after:

Template: {os.path.basename(template_path)}
RFQ A: {os.path.basename(path1)}
RFQ B: {os.path.basename(path2)}

Section Title	Section Brief	In Template?	In {os.path.basename(path1)}?	In {os.path.basename(path2)}?

Example (format only)
Template: template.md
RFQ A: rfq_v1.md
RFQ B: rfq_v2.md

| Section Title       | Section Brief                              | In Template? | In rfq_v1.md? | In rfq_v2.md? |
|---------------------|---------------------------------------------|--------------|---------------|---------------|
| Introduction        | Purpose and scope of the RFQ                | Yes          | Yes           | No            |
| Scope of Work       | Tasks and deliverables                      | Yes          | Yes           | Yes           |
| Evaluation Criteria | Metrics and weighting for proposal scoring  | Yes          | No            | Yes           |
| Past Performance    | Supplier case studies                       | Yes          | No            | No            |

""".strip()

# ── 4) Call LLM ──────────────────────────────────────────────────────────
    llm = LLMClient()
    resp = await llm.run_prompt([SystemMessage(content=rfq2rfq)])


    msg = resp[0] if isinstance(resp, list) and resp else resp
    table_md = getattr(msg, "content", str(msg)).strip()

    # ── 5) Package for LangGraph state ───────────────────────────────────────
    return Command(    
        update={
            "messages": [ToolMessage(content=table_md, tool_call_id=tool_call_id)],
            "current_step": "rfq2rfq complete",
        }
    )