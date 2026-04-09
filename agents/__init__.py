"""
Agent callables registered as LangGraph nodes.

Exports the compiled node functions used by ``graph.workflow`` (preference, retrieval,
comparison, recommendation). The Rainforest data-fetch node is wired in the graph
module directly.
"""

from agents.comparison_agent import comparison_agent
from agents.preference_agent import preference_agent
from agents.recommendation_agent import recommendation_agent
from agents.retrieval_agent import retrieval_agent

__all__ = [
    "preference_agent",
    "retrieval_agent",
    "comparison_agent",
    "recommendation_agent",
]
