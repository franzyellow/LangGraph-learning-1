import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import datetime
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import JsonOutputToolsParser, PydanticToolsParser
from langchain_deepseek import ChatDeepSeek
from schemas import AnswerQuestion, ReviseAnswer

parser = JsonOutputToolsParser(return_id=True)
parser_pydantic = PydanticToolsParser(tools=[AnswerQuestion])

load_dotenv()
LLM = ChatDeepSeek(model="deepseek-chat", temperature=0)
# The prompt for the actor agent
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert researcher. 
            Current time: {time}

            1. {first_instruction}
            2. Reflect and critique your answer. Be severe to maximize improvement. 
            3. Recommend search queries to research information and improve your answer."""
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat()
)

# Trial: populating the first instruction into the template
first_responder_prompt_template = actor_prompt_template.partial(first_instruction="Provide a detailed answer around 250 words.")
first_responder = first_responder_prompt_template | LLM.bind_tools(
    tools=[AnswerQuestion],
    tool_choice="AnswerQuestion",
)

revise_instructions = """Revise your previous answer using the new information.
    - You should use the previous critique to add important information to your answer.
        - You MUST include numerical citations in your revised answer to ensure it can be verified.
        - Add a "References" section to the bottom of your answer (which does not count towards the word limit). In form of:
            - [1] https://example.com
            - [2] https://example.com
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words.
"""
revise_prompt_template = actor_prompt_template.partial(first_instruction=revise_instructions)
revisor = revise_prompt_template | LLM.bind_tools(
    tools=[ReviseAnswer],
    tool_choice="ReviseAnswer",
)

if __name__ == "__main__":
    human_message = HumanMessage(content="Write about the LATEST features of Bactria in the Divide et Impera mod of Rome 2: Total War")
    chain = first_responder | parser_pydantic
    
    result = chain.invoke({"messages": [human_message]})
    print(result)
