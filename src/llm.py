from langchain_ollama import ChatOllama
from src.config import LLM_MODEL

def get_local_llm():
    "Returns llama model from ollama"
    return ChatOllama(model=LLM_MODEL,temperature=0.2)