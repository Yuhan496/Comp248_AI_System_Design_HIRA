import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

ROUTER_MODEL = "openai/gpt-oss-20b"
SUMMARY_MODEL = "openai/gpt-oss-20b"
REFLECTION_MODEL = "openai/gpt-oss-120b"
OLLAMA_MODEL = "llama3.2:3b"


def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return None

    return Groq(api_key=api_key, timeout=20, max_retries=0)
