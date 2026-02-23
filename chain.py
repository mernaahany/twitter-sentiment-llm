import os

import openai
import config  

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from sentiment.schema import SentimentOutput
from sentiment.prompts import system_prompt, user_prompt, Mode

parser = PydanticOutputParser(pydantic_object=SentimentOutput)

def _escape_curly_braces(text: str) -> str:
    # LangChain treats {var} as template placeholders.
    # Pydantic format instructions include JSON schema with { } so we must escape them.
    return text.replace("{", "{{").replace("}", "}}")

def build_chain(mode: Mode):
    model_name = "openai/gpt-4o-mini" if mode == "reasonable" else "openai/chatgpt-4o-latest"

    llm = ChatOpenAI(
    model=model_name,
    temperature=0,
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    max_tokens=800,   
    default_headers={
        "HTTP-Referer": "http://localhost",
        "X-Title": "Sentiment-Task"
    }
)


    fmt = _escape_curly_braces(parser.get_format_instructions())
    sys_text = system_prompt(mode, fmt)

    prompt = ChatPromptTemplate.from_messages([
        ("system", sys_text),
        ("user", "{content}")
    ])

    return prompt | llm | parser

def make_content(text: str) -> str:
    return user_prompt(text)

