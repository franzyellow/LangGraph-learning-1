import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, END
# StateGraph is the most generic graph one can have, being able to receive any state object
from node import run_agent_reasoning, tool_node

load_dotenv()

AGENT_REASONING = "agent_reasoning"
ACT = "act"
LAST = -1

def should_continue(state: MessagesState) -> str:
    if not state["messages"][LAST].tool_calls: # if the last message has no tool calls, we are done with a final answer
        return END
    return ACT

flow = StateGraph(MessagesState)
flow.add_node(AGENT_REASONING, run_agent_reasoning)
flow.set_entry_point(AGENT_REASONING)
flow.add_node(ACT, tool_node)

flow.add_conditional_edges(AGENT_REASONING, should_continue, {END:END, ACT:ACT})
# should_continue -- the function defining the condition triggers
# {END:END, ACT:ACT} -- nodes available as target for conditional edges
flow.add_edge(ACT, AGENT_REASONING)

app = flow.compile()
app.get_graph().draw_mermaid_png(output_file_path="flow.png")


if __name__ == "__main__":
    response = app.invoke({"messages": [HumanMessage(content="What is the Celsius temperature in Wuhan? List it and then triple it.")]})
    print(response["messages"][LAST].content)
