from langgraph.graph import StateGraph, START, END
from research_state import ResearchState

from agents import (
    router_agent,
    search_agent,
    summarization_agent,
    reflection_agent
)

def choose_next(state: ResearchState):
    return state["next_task"]

def build_workflow():

    graph = StateGraph(ResearchState)

    graph.add_node("router", router_agent)
    graph.add_node("search", search_agent)
    graph.add_node("summarization", summarization_agent)
    graph.add_node("reflection", reflection_agent)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        choose_next,
        {
            "search": "search",
            "summarization": "summarization",
            "reflection": "reflection",
            "end": END
        }
    )
    graph.add_edge("search", "router")
    graph.add_edge("summarization", "router")
    graph.add_edge("reflection", "router")


    return graph.compile()
