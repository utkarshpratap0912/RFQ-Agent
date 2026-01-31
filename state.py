# src/agents/rfq_agent/state.py

from __future__ import annotations
from typing import Annotated, Sequence, Dict, Any, List
from typing_extensions import TypedDict
from dataclasses import field

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

class State(TypedDict):
    """
    Main state for the RFQ agent workflow.
    """
    # auto-appended chat history
    messages: Annotated[Sequence[AnyMessage], add_messages]

    # gating flag for the intro/validation prompt
    asked_for_rfq: bool

    # populated by classification
    requirements: Dict[str, Any]
    selected_template: str

    # populated by generation
    rfq_document: str

    verified_rfq_document: str

    # tracks workflow progress ("init", "classification_complete", "generated", etc.)
    current_step: str

    # guards so we only notify once
    notified_classification: bool
    notified_generation: bool

    # error & correction flags for missing requirements
    classification_error: str        # any error message
    awaiting_correction: bool       # waiting on user to fix errors
    final_query: str                # the validated full‐query text
    initial_prompt_done: bool       # whether we’ve run the VALID/ask-for-more check
    
     # directory containing sample RFQ files for comparison
    sample_rfq_dir: str

    # indices of user-selected RFQ files for comparison (e.g., [1, 2])
    selected_rfq_indices: List[int]

def __init_state_defaults__(state: State) -> None:
    """
    Helper to initialize default values for all State fields.
    Called by the 'start' node.
    """
    state.update({
        "messages": [],                   # no history yet
        "asked_for_rfq": False,
        "requirements": {},               # nothing classified yet
        "selected_template": "",
        "rfq_document": "",
        "verified_rfq_document": "",

        "current_step": "init",
        "notified_classification": False,
        "notified_generation": False,
        "classification_error": "",
        "awaiting_correction": False,
        "final_query": "",
        "initial_prompt_done": False,
        "sample_rfq_dir": r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Multi-Agent RFQ\agents\src\agents\rfq_agent\sample_rfq",
        "selected_rfq_indices": [],
    })
