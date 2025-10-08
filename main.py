import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
from typing import List
from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.graph import END, MessageGraph
from chains import first_responder, revisor
from tool_executor import execute_tools

load_dotenv()
    
MAX_ITERATIONS = 2
builder = MessageGraph()
builder.add_node("draft", first_responder)
builder.add_node("execute_tools", execute_tools)
builder.add_node("revise", revisor)

builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")

def should_continue(state: List[BaseMessage]) -> str:
    count_tool_calls = sum(isinstance(item, ToolMessage) for item in state)
    if count_tool_calls > MAX_ITERATIONS:
        return END
    return "execute_tools"

builder.add_conditional_edges("revise", should_continue, {END:END, "execute_tools":"execute_tools"})
builder.set_entry_point("draft")

graph = builder.compile()

if __name__ == "__main__":
    result = graph.invoke("Write about the LATEST features of Bactria in the Divide et Impera mod of Rome 2: Total War.")
    # 提取工具调用的参数
   # 正确的访问方式
    tool_args = result[-1].tool_calls[0]["args"]

    # 输出 answer 和 references
    print("Answer:")
    print(tool_args["answer"])
    print("\nReferences:")
    for i, ref in enumerate(tool_args.get("references", []), 1):
        print(f"[{i}] {ref}")
