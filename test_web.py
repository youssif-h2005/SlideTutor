import os
from dotenv import load_dotenv

load_dotenv(".env")

from langchain_openai import ChatOpenAI
from core.web_search import web_search, build_web_prompt

llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    temperature=0,
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
)

question = "What is the elbow method in K-means?"

web = web_search(question)
print("web error:", web["error"], "| sources:", len(web["results"]))

prompt = build_web_prompt(question, [], web["results"])
print(llm.invoke(prompt).content)