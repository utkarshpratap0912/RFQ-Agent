# src/agents/rfq_agent/graph.py

from uuid import uuid4
from typing import Any, Dict, Union, Literal, cast
from pydantic import BaseModel

from langchain_core.messages import AnyMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from state import State
from chat import chat
from tools import generate_rfq_tool, compare_rfq2template_tool, compare_rfq2rfq_tool

rfq_tools = [generate_rfq_tool, compare_rfq2template_tool, compare_rfq2rfq_tool]

# 1) Wrap your tool(s) in a ToolNode
tool_node = ToolNode(rfq_tools)

# 2) Decide when to call tools vs. end
def tools_condition(
    state: Union[list[AnyMessage], dict[str, Any], BaseModel],
    messages_key: str = "messages",
) -> Literal["tools", "__end__"]:
    """Use in the conditional_edge to route to the ToolNode if the last message."""
    if isinstance(state, list):
        ai_message = state[-1]
    elif isinstance(state, dict) and (messages := state.get(messages_key, [])):
        ai_message = messages[-1]
    elif messages := getattr(state, messages_key, []):
        ai_message = messages[-1]
    else:
        raise ValueError(f"No messages found in input state to tool_edge: {state}")
    if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
        return "tools"
    return "__end__"


# 3) Initialize all keys so nodes never KeyError
async def start(
    state: State,
    config: RunnableConfig,
    *,
    store: Any = None
) -> Dict[str, Any]:
    
    message_group_id = state.get("message_group_id", None)
    if not message_group_id:
        message_group_id = str(uuid4())
        
    return {
    "message_group_id": message_group_id,
    "requirements": {},
    "rfq_document": "",
    "verified_rfq_document": "",
    "asked_for_rfq": False,
    "selected_template": "",
    "current_step": "init",
    "classification_error": "",
    "final_query": "",
    "notified_classification": False,
    "notified_generation": False,
    "awaiting_correction": False,
    "initial_prompt_done": False,
    "sample_rfq_dir": r"C:\Users\UTKARSH\Desktop\Work\Project\SENSECLOUD\Multi-Agent RFQ\agents\src\agents\rfq_agent\sample_rfq",
    "selected_rfq_indices": []
}


workflow = StateGraph(State)

# Start node: runs initializer
workflow.add_node("init", start)
# Chat node: processes user messages and orchestrates tools
workflow.add_node("chat", chat)
# Tools node: executes RFQ-specific tools
workflow.add_node("tools", tool_node)

# Edges: START -> init -> chat
workflow.add_edge(START, "init")
workflow.add_edge("init", "chat")
# After chat: either tools or end
workflow.add_conditional_edges("chat", tools_condition, ["tools", END])
# Tools -> chat loop back
workflow.add_edge("tools", "chat")

# Compile into a runnable agent
rfq_agent = workflow.compile(name="rfq_agent")
