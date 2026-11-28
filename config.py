"""Shared GroqCloud model configuration. Member 4.

Adapted from Week 9 Lab 3 / config.py.
"""
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq


class Config:
    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv("GROQ_API_KEY")
        self.model_name = os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-20b")

    def get_llm(self):
        if not self.api_key or self.api_key == "replace_with_your_own_key":
            raise RuntimeError("Set GROQ_API_KEY in your local .env file")
        return ChatGroq(api_key=self.api_key, model=self.model_name,
                        temperature=0.1)
