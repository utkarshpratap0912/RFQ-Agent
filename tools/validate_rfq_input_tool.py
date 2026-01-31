
import os
import json
import random
import string
from datetime import datetime, date
from typing import Any, Dict, Annotated


from langchain_core.messages import SystemMessage, AIMessage
from src.services.llm import LLMClient
from state import State
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, Send

from langchain_core.tools import tool, InjectedToolArg
from langgraph.prebuilt import InjectedState
from langchain_core.messages import ToolMessage
from langchain_core.tools.base import InjectedToolCallId

from tools.generate_rfq_tool import generate_rfq_tool

 


REQUIRED_KEYS_MD = """### Mandatory RFQ Fields

#### Core RFQ Metadata
- Company name/Agency name
- Procurement title
- Procurement reference number
- Release date (day month year)
- Deadline for Questions (time day month year)
- Deadline for Quotes (time day month year)

#### Buyer Identity & Address
- Buyer’s legal name
- Buyer website
- Buyer city

#### Point of Contact & Submission
- Point of Contact name
- Point of Contact title/role
- Point of Contact email
- Submission email or GETS address

#### Commercial Terms
- Offer validity period (months)

#### Scope (Goods / Services)
- Goods description
- Example goods
- Services description
- Example services

#### Capability & Capacity Requirements
- Required experience / track record
- Required skills / capability
- Required processes / capacity
- Required solution
- Required timeframe
- Broader Outcomes

#### Scoring Scale
- Scoring Scale
- EXCELLENT (9–10)
- GOOD (7–8)
- ACCEPTABLE (5–6)
- RESERVATIONS (3–4)
- SERIOUS RESERVATIONS (1–2)
- UNACCEPTABLE (0)
"""

    
@tool("validate_rfq_input_tool", return_direct=False, parse_docstring=True)
async def validate_rfq_input_tool(
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[dict, InjectedState],
    *,
    config: Annotated[RunnableConfig, InjectedToolArg],
) -> Dict[str, Any]:
    """
    Validate a free-form RFQ query to confirm that all mandatory fields are present.
    This tool will:
      1. Analyse the user’s RFQ text and extract key–value information.
      2. Compare the extracted keys against REQUIRED_KEYS, treating synonyms as equivalent.
      3. Return a one-line JSON verdict:
         {{"status":"COMPLETE"}}
         or
         {{"status":"INCOMPLETE","missing_fields":[...]}}.
      4. This tool is automatically invoked before generate_rfq_tool; generation proceeds only when the verdict is COMPLETE.
    
    Args:
      No extra args—everything is pulled from state["final_query"] and state.
    
    Returns:
      A dict with:
        - messages: [ToolMessage] wrapping {{"name":…, "arguments":…}}
        - validation_verdict: the raw JSON string
        - current_step: validation_complete
    """
    # ── 1. Grab user text ────────────────────────────────────────────────
    user_q = state.get("final_query", "").strip()
    if not user_q:
        return {}
    
    history = state.get("messages", [])

    llm = LLMClient()

    # ── 2. Build prompt ────────────────────────────────────────────────
    prompt="""
    You are a senior procurement analyst.

Objective
---------
Decide whether **USER_TEXT** contains *all* mandatory RFQ fields listed in **REQUIRED_KEYS**.  
Make this judgment on meaning, not exact wording:

• Treat obvious synonyms, abbreviations, plural/singular variants, and
  common paraphrases as equivalent.  
  – Example 1: “submission deadline”, “due date”, or “last date for quotes”  
    → all satisfy **Deadline for Quotes (time day month year)**.  
  – Example 2: “buyer name”, “purchasing agency”, or “contracting authority”  
    → all satisfy **Buyer’s legal name**.

• Ignore capitalization and punctuation when matching.

USER_TEXT
\"\"\"{user_text}\"\"\"

REQUIRED_KEYS
{mandatory}

Decision Process
----------------
1. **Normalise text**  
   – Lower-case, strip punctuation, collapse multiple spaces.  
2. **Semantic check**  
   – For each key in REQUIRED_KEYS, scan USER_TEXT for a phrase or sentence
     that conveys the same concept (use synonym / paraphrase reasoning).  
3. **Missing list**  
   – Collect every REQUIRED_KEYs whose meaning is not present anywhere in USER_TEXT.
4. If there are any extra fields in the USER_TEXT as compared to the REQUIRED_KEYS , then let them be as they are. 


Output
------
Return one single line of JSON only:
  {{"status":"COMPLETE"}}
or
  {{"status":"INCOMPLETE","missing_fields":[ "...", ... ]}}
Do not wrap the JSON in back-ticks.
"""


    # ── 3. Call LLM ──────────────────────────────────────────────────────
    
    print("#"*60,prompt)
    verdict_raw = await llm.run_prompt(
            prompt,
            context={
                "mandatory": REQUIRED_KEYS_MD,
                "user_text": user_q,
                },
            history=history,
            hidden_prompt=False,
            # message_group_id=message_group_id,
        ),
    # llm.run_prompt([*history, SystemMessage(content=prompt),])
    # verdict_text = (
    #     verdict_raw.strip()
    #     if isinstance(verdict_raw, str)
    #     else getattr(verdict_raw, "content", str(verdict_raw)).strip()
    # )
    
    def extract_verdict_text(verdict_raw):
        import json

        # If verdict_raw is a tuple/list with one element, unwrap it
        if isinstance(verdict_raw, (list, tuple)) and len(verdict_raw) == 1:
            verdict_raw = verdict_raw[0]

        # If it's a string, just return
        if isinstance(verdict_raw, str):
            return verdict_raw.strip()

        # If it's a dict with 'content'
        if isinstance(verdict_raw, dict) and "content" in verdict_raw:
            return verdict_raw["content"].strip()

        # If it's an object with 'content' attribute
        if hasattr(verdict_raw, "__dict__") and "content" in verdict_raw.__dict__:
            return verdict_raw.__dict__["content"].strip()

        # Fallback to string conversion
        return str(verdict_raw).strip()

    verdict_text = extract_verdict_text(verdict_raw)
    
    print("*"*60,verdict_text)
    # ── 4. Parse or fallback ─────────────────────────────────────────────
    try:
        verdict_obj = json.loads(verdict_text)
        assert isinstance(verdict_obj, dict) and "status" in verdict_obj
    except Exception:
        verdict_obj = {
            "status": "INCOMPLETE",
            "missing_fields": ["(unable to parse LLM response)"],
        }
        verdict_text = json.dumps(verdict_obj)
        print("#"*60,history)

    # ── 5. Branch on verdict ────────────────────────────────────────────
    if verdict_obj["status"] == "COMPLETE":
        # all fields present → generate the RFQ
        return await generate_rfq_tool.ainvoke(
            {
                # "tool_call_id": tool_call_id,
                # "state": state
            },
            config=config,
        )
      
    else:
        
        # return verdict_raw
        # some fields missing → tell the user which ones
        missing = verdict_obj.get("missing_fields", [])
        missing_list = "\n".join(f"- {field}" for field in missing)
        ai_prompt = (
            "Your RFQ request is missing the following mandatory fields:\n"
            f"{missing_list}\n\n"
            "Please provide these details so I can generate the RFQ."
        )
        return Command(
            update={
                "messages": [
                    ToolMessage(tool_call_id=tool_call_id, content=ai_prompt)
                ],
                "validation_verdict": verdict_text,
                "current_step": "validation_complete",
            }
        )

