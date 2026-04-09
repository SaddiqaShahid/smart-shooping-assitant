"""
LangGraph workflow for the Intelligent Shopping Advisor.

Defines a linear pipeline: preference extraction → Amazon search (Rainforest) →
database retrieval → multi-criteria comparison → natural-language recommendations.
The compiled graph is exposed as module-level ``workflow`` for ``invoke()`` calls
from the Streamlit front end.
"""

from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

from agents.comparison_agent import comparison_agent
from agents.preference_agent import preference_agent
from agents.recommendation_agent import recommendation_agent
from agents.retrieval_agent import retrieval_agent
from agents.rainforest_agent import rainforest_agent


class ShoppingState(TypedDict, total=False):
    """
    Shared dictionary carried through every LangGraph node.

    Keys are optional (``total=False``) because nodes incrementally populate state.
    """

    # User input
    query: str
    user_query: str

    # Preference agent
    preferences: Dict[str, Any]

    # Rainforest / legacy scraping metadata
    scraping_done: bool
    scraping_source: str
    scraping_category: str
    rainforest_products: List[Dict[str, Any]]

    # Retrieval & comparison
    retrieved_products: List[Dict[str, Any]]
    compared_products: List[Dict[str, Any]]
    comparison_table: List[Dict[str, Any]]
    comparison_results: List[Dict[str, Any]]

    # Recommendation agent
    recommendations: List[Dict[str, Any]]
    final_summary: str

    # Status and UX hints for optional UI bindings
    error: str
    agent_status: str
    error_message: str
    avatar_state: str
    progress_message: str
    general_advice: str
    trade_off_summary: str
    avatar_message: str


def after_preference(_state: ShoppingState) -> str:
    """
    Routing callback after the preference node completes.

    Always continues to the Rainforest node, which may serve cache or call the API.

    Args:
        _state: Current graph state (unused; signature required by LangGraph).

    Returns:
        Name of the next node: ``\"rainforest\"``.
    """
    return "rainforest"


def build_workflow():
    """
    Construct and compile the shopping advisor LangGraph workflow.

    Node order:
        ``preference`` → ``rainforest`` → ``retrieval`` → ``comparison`` →
        ``recommendation`` → ``END``.

    Returns:
        A compiled graph object with an ``invoke`` method (LangGraph API).
    """
    graph = StateGraph(ShoppingState)

    graph.add_node("preference", preference_agent)
    graph.add_node("rainforest", rainforest_agent)
    graph.add_node("retrieval", retrieval_agent)
    graph.add_node("comparison", comparison_agent)
    graph.add_node("recommendation", recommendation_agent)

    graph.set_entry_point("preference")
    graph.add_conditional_edges(
        "preference",
        after_preference,
        {"rainforest": "rainforest"},
    )
    graph.add_edge("rainforest", "retrieval")
    graph.add_edge("retrieval", "comparison")
    graph.add_edge("comparison", "recommendation")
    graph.add_edge("recommendation", END)

    return graph.compile()


# Singleton graph instance used by ``app.py`` and scripts.
workflow = build_workflow()
