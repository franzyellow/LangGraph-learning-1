import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage
from react import LLM, tools

load_dotenv()

SYSTEM_MESSAGE = """
You are a helpful assistant that can use tools to answer questions.
"""

def run_agent_reasoning(state: MessagesState) -> MessagesState:
    """
    Run the agent reasoning node.
    """
    messages = [SystemMessage(content=SYSTEM_MESSAGE)] + state["messages"]
    response = LLM.invoke(messages)
    # *state["messages"] contains available message history at the current iteration of state
    return {"messages": [response]}

tool_node = ToolNode(tools)