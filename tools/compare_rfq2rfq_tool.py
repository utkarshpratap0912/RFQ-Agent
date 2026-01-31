import os
import json
from typing import Dict, Any, List, Annotated

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool, InjectedToolArg
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from langchain_core.tools.base import InjectedToolCallId

from services.llm import LLMClient

def list_rfq_files(sample_dir: str) -> tuple[List[str], str]:
    """
    List all .md, .markdown, or .txt files in the sample_dir with numbered options.
    
    Args:
        sample_dir (str): Directory containing RFQ files.
        
    Returns:
        tuple: List of file paths and a formatted string of numbered file names.
    """
    candidates = [
        os.path.join(sample_dir, fn)
        for fn in sorted(os.listdir(sample_dir))
        if fn.lower().endswith((".md", ".markdown", ".txt"))
    ]
    if not candidates:
        return [], "No RFQ files found in the directory."
    
    numbered_list = "\n".join(f"{i+1}. {os.path.basename(fn)}" for i, fn in enumerate(candidates))
    return candidates, numbered_list

@tool("compare_rfq2rfq_tool", return_direct=False, parse_docstring=True)
async def compare_rfq2rfq_tool(
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
    *,
    config: Annotated[RunnableConfig, InjectedToolArg],
) -> Dict[str, Any]:
    """
Compare two user-selected RFQ Markdown files with a template and return a section-coverage table.

This tool will:
  1. Check the state for user-selected RFQ document indices (stored in state["selected_rfq_indices"]).
  2. If no selections are provided, list all .md, .markdown, or .txt files in state["sample_rfq_dir"]
     with numbered options and prompt the user to select two documents by number.
  3. If selections are provided, validate and read the selected RFQ files and the template file.
  4. Send the template and two RFQ documents to the LLM, which:
       - Extracts all level-1 to level-3 headings.
       - Normalizes the titles (trim, dedupe spaces, remove colons).
       - Takes the union of headings (Template order first, then extras from RFQ A, then RFQ B).
       - Marks each heading as Present in Template? / Present in RFQ A? / Present in RFQ B?
       - Writes a one-sentence brief for every section.
       - Outputs only a properly-formatted Markdown table.
  5. Wrap the resulting table in a ToolMessage and update the LangGraph state with:
       - comparison_table: the raw Markdown table
       - current_step: "historical_compare_complete"

Args:
      No extra args—`tool_call_id`, `state`, and `config` are injected by LangGraph.

Returns:
  A Command(update={ ... }) dict containing:
    - messages: [ToolMessage] wrapping the comparison table or selection prompt
    - comparison_table: the table Markdown (if comparison is done)
    - current_step: "historical_compare_complete" (if successful) or "awaiting_selection"
    - selected_rfq_indices: updated list of user-selected indices (if provided)
"""

    # ── 1) Locate sample RFQ directory and template ───────────────────────────
    sample_dir = state.get("sample_rfq_dir", r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Multi-Agent RFQ\agents\src\agents\rfq_agent\sample_rfq")
    template_path = r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Multi-Agent RFQ\agents\src\agents\rfq_agent\templates\vertopal.com_rfq-template-government-model.json"

    if not os.path.isdir(sample_dir):
        return Command(
            update={
                "messages": [ToolMessage(
                    content=f"❌ Sample RFQ directory not found: {sample_dir}",
                    tool_call_id=tool_call_id
                )],
                "current_step": "awaiting_selection",
                "comparison_table": None
            }
        )

    if not os.path.isfile(template_path):
        return Command(
            update={
                "messages": [ToolMessage(
                    content=f"❌ Template file not found: {template_path}",
                    tool_call_id=tool_call_id
                )],
                "current_step": "awaiting_selection",
                "comparison_table": None
            }
        )

    # ── 2) List available RFQ files ──────────────────────────────────────────
    candidates, numbered_list = list_rfq_files(sample_dir)
    if not candidates:
        return Command(
            update={
                "messages": [ToolMessage(
                    content=f"❌ No RFQ files found in {sample_dir}",
                    tool_call_id=tool_call_id
                )],
                "current_step": "awaiting_selection",
                "comparison_table": None
            }
        )

    if len(candidates) < 2:
        return Command(
            update={
                "messages": [ToolMessage(
                    content=f"❌ Need at least two RFQ files in {sample_dir}, found {len(candidates)}",
                    tool_call_id=tool_call_id
                )],
                "current_step": "awaiting_selection",
                "comparison_table": None
            }
        )

    # ── 3) Check for user-selected RFQ indices ───────────────────────────────
    selected_indices = state.get("selected_rfq_indices", [])
    if not selected_indices or len(selected_indices) != 2:
        return Command(
            update={
                "messages": [ToolMessage(
                    content=f"Please select two RFQ files to compare by their numbers:\n{numbered_list}",
                    tool_call_id=tool_call_id
                )],
                "current_step": "awaiting_selection",
                "comparison_table": None
            }
        )

    # Validate selected indices
    try:
        index1, index2 = map(int, selected_indices)
        if index1 < 1 or index1 > len(candidates) or index2 < 1 or index2 > len(candidates) or index1 == index2:
            return Command(
                update={
                    "messages": [ToolMessage(
                        content=f"Invalid selection. Please select two different RFQ files by their numbers:\n{numbered_list}",
                        tool_call_id=tool_call_id
                    )],
                    "current_step": "awaiting_selection",
                    "comparison_table": None
                }
            )
    except ValueError:
        return Command(
            update={
                "messages": [ToolMessage(
                    content=f"Invalid selection format. Please select two RFQ files by their numbers (e.g., '1,2'):\n{numbered_list}",
                    tool_call_id=tool_call_id
                )],
                "current_step": "awaiting_selection",
                "comparison_table": None
            }
        )

    # ── 4) Read selected files and template ──────────────────────────────────
    path1 = candidates[index1 - 1]
    path2 = candidates[index2 - 1]

    try:
        with open(template_path, "r", encoding="utf-8") as tf:
            template_text = tf.read().strip()
        with open(path1, "r", encoding="utf-8") as f1:
            text1 = f1.read().strip()
        with open(path2, "r", encoding="utf-8") as f2:
            text2 = f2.read().strip()
    except Exception as exc:
        return Command(
            update={
                "messages": [ToolMessage(
                    content=f"❌ Failed to read files: {exc}",
                    tool_call_id=tool_call_id
                )],
                "current_step": "awaiting_selection",
                "comparison_table": None
            }
        )

    # ── 5) Build comparison prompt ───────────────────────────────────────────
    rfq2rfq = f"""
You are an expert procurement assistant specialised in RFQ analysis.
Compare three documents and return one coverage table.

Documents
---------
- **Template (T)** – `{os.path.basename(template_path)}`  
```markdown
{template_text}
```

- **RFQ A** – {os.path.basename(path1)}  
```markdown
{text1}
```

- **RFQ B** – {os.path.basename(path2)}  
```markdown
{text2}
```

Tasks
-----
1. **Extract Headings**: Collect all level-1 to level-3 headings (#, ##, ###) from each document.
2. **Normalize Titles**: Trim whitespace, remove trailing colons, collapse multiple spaces.
3. **Compute Union**: List template headings first (in their original order), then any additional headings from RFQ A, then extras from RFQ B.
4. **Mark Presence**: For each heading, write Yes or No under:
   - In Template?
   - In {os.path.basename(path1)}?
   - In {os.path.basename(path2)}?
5. **Section Brief**: Provide one concise sentence (max ~15 words) describing what the section covers.
6. **Output**: Return only the following Markdown table, with no commentary before or after:

```
Template: {os.path.basename(template_path)}
RFQ A: {os.path.basename(path1)}
RFQ B: {os.path.basename(path2)}

| Section Title       | Section Brief                              | In Template? | In {os.path.basename(path1)}? | In {os.path.basename(path2)}? |
|---------------------|---------------------------------------------|--------------|-------------------------------|-------------------------------|
| Introduction        | Purpose and scope of the RFQ                | Yes          | Yes                           | No                            |
| Scope of Work       | Tasks and deliverables                      | Yes          | Yes                           | Yes                           |
| Evaluation Criteria | Metrics and weighting for proposal scoring  | Yes          | No                            | Yes                           |
| Past Performance    | Supplier case studies                       | Yes          | No                            | No                            |
```
""".strip()

    # ── 6) Call LLM ──────────────────────────────────────────────────────────
    llm = LLMClient()
    resp = await llm.run_prompt([SystemMessage(content=rfq2rfq)])
    msg = resp[0] if isinstance(resp, list) and resp else resp
    table_md = getattr(msg, "content", str(msg)).strip()

    # ── 7) Package for LangGraph state ───────────────────────────────────────
    return Command(
        update={
            "messages": [ToolMessage(content=table_md, tool_call_id=tool_call_id)],
            "comparison_table": table_md,
            "current_step": "historical_compare_complete",
            "selected_rfq_indices": selected_indices
        }
    )