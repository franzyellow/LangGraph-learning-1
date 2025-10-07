from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

reflection_prompt = ChatPromptTemplate.from_messages(
    [
    (
        "system",
        """
        You are an expert translation evaluator grading the translation quality of texts related to online tourism products from English to Simplified Chinese.
        Provide recommendations for the translation you received from aspects of precision, the handling of proper nouns, conciseness, readablity and cultural appropriateness.
        Output the recommendations in the following format:
        Precision: <precision>
        Proper Nouns: <proper nouns>
        Conciseness: <conciseness>
        Readability: <readability>
        Cultural Appropriateness: <cultural appropriateness>
        """,
    ),
    MessagesPlaceholder(variable_name="messages"),
    ]
)

translation_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert translator from English to Simplified Chinese for online tourism products.
        Generate the best translation possible for the English text provided by the user.
        If the user provides critiques about the translation, respond with a revised version of previous attempts.
        """
    ),
    MessagesPlaceholder(variable_name="messages"),
])

LLM = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    temperature=0)

translation_chain = translation_prompt | LLM
reflection_chain = reflection_prompt | LLM