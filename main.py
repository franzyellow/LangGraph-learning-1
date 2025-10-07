import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from chains import translation_chain, reflection_chain

load_dotenv()

class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages] 
    # a command telling LangGraph when and how to handle state updates: append new items to the value of a key
    # add_messages: a graph "reducer" that appends new items to the value of a key

REFLECT = "reflect"
TRANSLATE = "translate"

def translation_node(state: MessageGraph) -> MessageGraph:
    return {"messages": [translation_chain.invoke(state["messages"])]} 
    # invoke it with all the messages available in the state so far
    # Remember that a state is in the form of a dictionary

def reflection_node(state: MessageGraph) -> MessageGraph:
    result = reflection_chain.invoke(state["messages"])
    return {"messages": [HumanMessage(content=result.content)]} # Heuristically manipulate the reflection text as human message

builder = StateGraph(state_schema=MessageGraph)
builder.add_node(TRANSLATE, translation_node) # node name, node function to be encoded
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(TRANSLATE) # Actually creating an edge from the bulit-in __start__ node to the TRANSLATE node

def should_continue(state: MessageGraph): # The function required for a conditional edge, can even enocde a LLM for decision making
    if len(state["messages"]) >= 6:
        return END
    return REFLECT

builder.add_conditional_edges(TRANSLATE, should_continue, {REFLECT: REFLECT, END: END})
builder.add_edge(REFLECT, TRANSLATE)

graph = builder.compile()
# 注释掉有问题的mermaid渲染，改为打印文本描述
print("Graph structure:")
print(graph.get_graph().draw_mermaid())

if __name__ == "__main__":
    # 正确的输入格式：需要包装在messages列表中
    inputs = {
        "messages": [HumanMessage(content="""
    The Modern Contemporary Museum Amsterdam (Moco) is located inside Villa Alsberg, a townhouse that dates back to 1904, bang in the heart of Amsterdam's Museumplein. See more than 50 original Banksys next to works by other artworld trailblazers like Kusama, Roy Lichtenstein, Dali, and more! The museum also features ever-revolving exhibitions.

    Banksy: Laugh Now is the first Banksy exhibition to be shown in an institutionalized art venue. Moco doesn't claim to have Banksy's endorsement, yet it presents a rare chance for a glimpse at his artwork. This includes Beanfield, which before this, hadn't been displayed anywhere since 2009.

    Famed street art pieces like the Laugh Now series, Barcode, Girl with Balloon, and Love Is In The Air (Flower Thrower) are all here. You can also see Banksy's confrontational indoor works that you may not have seen before, juxtaposed against the classic, conservative style of an elegant townhouse.

    Some works were rescued from the rubble of demolished buildings, which gives you an idea of how valuable they are!

    On the lower ground floor, the museum showcases other influential artists like Keith Haring, KAWS, and more in immersive exhibition spaces. Secure your Moco Museum Amsterdam tickets to get into the city's coolest art museum!
    """)]
    }

    response = graph.invoke(inputs)
    print("Translation result:")
    print(response["messages"][-1].content)
    





