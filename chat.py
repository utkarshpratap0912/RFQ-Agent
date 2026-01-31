import uuid
from datetime import datetime

from typing import (
    Any,
    Literal,
    Union,
    cast,
)

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    SystemMessage,
    merge_message_runs,
    trim_messages,
    ToolMessage,
    HumanMessage
)
from langchain_core.runnables import RunnableConfig

from state import State
from utils.utils import clean_input
from store import MemoryStore
from services.llm import LLMClient
from config import AZURE_OPENAI_MODEL_NAME
from tools import generate_rfq_tool, compare_rfq2rfq_tool, compare_rfq2template_tool

from langgraph.store.base import BaseStore
llm_client = LLMClient(model_name=AZURE_OPENAI_MODEL_NAME)

rfq_tools = [generate_rfq_tool, compare_rfq2rfq_tool, compare_rfq2template_tool]

RFQ_SUPERVISOR = """
You are the RFQ-Supervisor, tasked with dispatching user requests to the appropriate RFQ tools:

- If the user asks to **generate** or **create** or **produce** an RFQ document
  (e.g. “Please generate an RFQ,” “Create an RFQ using these inputs,” “I need an RFQ”), immediately call the **generate_rfq_tool** tool.  
  If the tool returns a validation error (e.g., missing fields), treat it as the final response and output it as-is.
  If the tool returns a generated RFQ, treat it as the final response.

- If the user asks to **check compliance** or **validate** an existing RFQ against regulations
  (e.g. “Validate this RFQ,” “Check policy compliance,” “Does this RFQ meet FAR rules?”),
  call the **compliance_check** tool and treat its output as the final response.

- If the user asks to **compare** an RFQ with another historical RFQ
  (e.g. “Compare this RFQ to my last one,” “Show me what’s missing relative to our previous RFQ”),
  immediately call the **compare_rfq2rfq_tool** tool and treat its output as the final response.
  Do not ask the user to upload or specify documents; the tool will use its default sample files.

- If the user asks to **compare** an RFQ against a standard template
  (e.g. “How does this RFQ stack up against our template?” “Compare to the standard RFQ format”),
  immediately call the **compare_rfq2template_tool** tool and treat its output as the final response.
  Do not ask the user which RFQ or which template to use; the tool will rely on its built-in defaults.

Behavior:
- Output nothing else—simply invoke the correct tool(s) in the sequence described above.
- If a tool returns a response (e.g., validation error, comparison table, or generated RFQ), treat it as the final response and do not loop back for further processing.
- Do not echo or repeat the user’s request.
- Wait for each tool’s response before proceeding.

Use this prompt as your system instruction at the start of each turn.
"""

async def chat(state: State, config: RunnableConfig, *, store: BaseStore) -> dict[str, Any]:
    """Initialize the workflow, load user preferences, and handle tool responses."""
    storeService = MemoryStore(store, config)
    message_group_id = state.get("message_group_id")
    memory = await storeService.get_user_profile()
    latest_message = state.get("messages")[-1]
    latest_message.message_group_id = message_group_id
    latest_message_content = latest_message.content if latest_message else ""
    if latest_message.type == "tool":
        latest_message_content = clean_input(latest_message_content)

    user_query = str(latest_message_content) + str(RFQ_SUPERVISOR)
    
    if memory:
        memory = clean_input(str(memory.value))
        latest_message_content += (
            " For context here is some information about user and their preferences. This is for you to know more about the user. Only use this for the context."
            + str(memory)
        )
    print("latest_message_content", latest_message_content)

    trimmedStateMessages = trim_messages(
        state.get("messages", []),
        max_tokens=80000,  # adjust for model's context window minus system & files message
        token_counter=llm_client.llm,
        strategy="last",
        include_system=False,  # Not needed since systemMessage is added separately
        allow_partial=True,
    )

    llm_client.bind_tools(rfq_tools, parallel_tool_calls=False)

    response = await llm_client.run_prompt(
        user_query,
        context={"current_date": datetime.now().isoformat()},
        history=trimmedStateMessages,
        hidden_prompt=False,
        message_group_id=message_group_id,
    )

    # Handle tool call responses
    if isinstance(response, list) and any(isinstance(msg, ToolMessage) for msg in response):
        # If the response contains a ToolMessage, convert it to an AIMessage
        tool_message = next(msg for msg in response if isinstance(msg, ToolMessage))
        return {
            "messages": [AIMessage(content=tool_message.content)],
            "final_query": latest_message_content,
        }
    elif isinstance(response, ToolMessage):
        # Direct ToolMessage from the tool
        return {
            "messages": [AIMessage(content=response.content)],
            "final_query": latest_message_content,
        }
    else:
        # Cast as AIMessage if not a ToolMessage
        response = cast(AIMessage, response)
        return {
            "messages": [response],
            "final_query": latest_message_content,
        }