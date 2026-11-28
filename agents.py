"""Four simple HIRA agent functions, all accepting shared HIRAState.

Router and Summarizer: Member 4.
Search: Member 3.
Reflection: Member 5 (or reassigned for a 4-person group).

References: Week 9 Lab 3 / booking_agent.py; Week 10 Lab 2 / agent.py;
RAG Exercise 2; metareasoning example.

Each agent must return a dictionary of state updates, not a new graph.
"""
from hira_state import HIRAState


def router_agent(state: HIRAState) -> dict:
    """Return {'source': 'LOCAL' or 'PUBMED'}."""
    raise NotImplementedError("Member 4: implement router")


def search_agent(state: HIRAState) -> dict:
    """Return {'documents': list_of_langchain_Document_objects}."""
    raise NotImplementedError("Member 3: implement search")


def summarization_agent(state: HIRAState) -> dict:
    """Return {'summary': text, 'attempts': updated_count}."""
    raise NotImplementedError("Member 4: implement summarization")


def reflection_agent(state: HIRAState) -> dict:
    """Return {'reflection_status': 'PASS'/'REVISE', 'feedback': text}."""
    raise NotImplementedError("Member 5: implement reflection")
