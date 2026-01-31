#!/usr/bin/env python3
"""
Entry point to run the RFQ Agent from the terminal.
This script configures a dummy in-memory store, loads environment variables, adjusts PYTHONPATH, and starts a REPL.
"""
import os
import sys
import asyncio
from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import HumanMessage, ToolMessage, AIMessage
from langgraph.store.base import BaseStore
from state import State

# Determine script directory and add project root to PYTHONPATH
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Load environment variables
load_dotenv(os.path.join(script_dir, ".env"))

# Import the compiled RFQ agent graph
from graph import rfq_agent

# Dummy store implementing BaseStore interface
class DummyStore(BaseStore):
    async def aget(self, namespace, key, default=None):
        return default

    async def aput(self, namespace, key, value):
        return None

    def get(self, namespace, key, default=None):
        return default

    def put(self, namespace, key, value):
        return None

    async def asearch(self, namespace_prefix, query, limit, offset):
        return []

    async def abatch(self, keys, default=None):
        return {k: default for k in keys}

    def batch(self, items):
        return {k: self.get(k[0], k[1]) for k in items.keys()}

async def repl():
    """
    Simple REPL for interacting with the RFQ agent.
    Type 'exit' or 'quit' to end the session.
    """
    print("RFQ Agent CLI started. Type 'exit' to quit.")

    # Initialize dummy store and config
    store_backend = DummyStore()
    config = RunnableConfig(configurable={}, recursion_limit=50)
    state = State(messages=[])  # Initialize state

    while True:
        # Display the latest tool or AI message
        latest_msg = next((msg for msg in reversed(state.get("messages", [])) if isinstance(msg, (ToolMessage, AIMessage))), None)
        if latest_msg:
            print(f"Agent: {latest_msg.content}")

        # Get user input
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting RFQ Agent. Goodbye!")
            break
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        # Update state with user input as HumanMessage
        state["messages"].append(HumanMessage(content=user_input))

        # Invoke the agent asynchronously
        try:
            result = await rfq_agent.ainvoke(state, config=config, store=store_backend)
            state = result
        except Exception as e:
            print(f"Error: {e}")
            state["messages"].append(ToolMessage(
                content=f"Error occurred: {e}. Please try again with 'generate RFQ', 'compare RFQs', 'compare to template', or 'validate RFQ'.",
                tool_call_id="error"
            ))
            continue

if __name__ == "__main__":
    asyncio.run(repl())