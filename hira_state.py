"""Shared LangGraph state. See Week 9 Lab 3 / travel_state.py.

Member 1: Agree on these field names with the team before other agents
start coding. Each node should return only the keys it updates.
"""
from typing import TypedDict
from langchain_core.documents import Document


class HIRAState(TypedDict, total=False):
    question: str
    source: str
    documents: list[Document]
    summary: str
    reflection_status: str
    feedback: str
    attempts: int
    error: str
