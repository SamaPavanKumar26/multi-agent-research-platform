"""LangGraph workflow definition for the multi-agent research platform."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from agents import (
    critic_node,
    data_node,
    experiment_node,
    hypothesis_node,
    literature_node,
    report_node,
    research_lead_node,
)
from state import ResearchState


def route_after_critic(state: ResearchState) -> str:
    """Routing only reads state: return to hypothesis up to max_retries, else report."""
    approved = bool(state.get("critic_approved", False))
    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", 2))

    if not approved and retry_count <= max_retries:
        return "hypothesis"
    return "report"


def build_graph(
    node_overrides: dict[str, Callable[[ResearchState], dict[str, Any]]] | None = None,
    progress_callback: Callable[[str], None] | None = None,
):
    """Build and compile the LangGraph StateGraph."""
    overrides = node_overrides or {}

    def _wrap(name: str, fn: Callable[[ResearchState], dict[str, Any]]):
        if progress_callback is None:
            return fn

        def _wrapped(state: ResearchState) -> dict[str, Any]:
            progress_callback(name)
            return fn(state)

        return _wrapped

    graph = StateGraph(ResearchState)
    graph.add_node("research_lead", _wrap("research_lead", overrides.get("research_lead", research_lead_node)))
    graph.add_node("literature", _wrap("literature", overrides.get("literature", literature_node)))
    graph.add_node("data", _wrap("data", overrides.get("data", data_node)))
    graph.add_node("hypothesis", _wrap("hypothesis", overrides.get("hypothesis", hypothesis_node)))
    graph.add_node("experiment", _wrap("experiment", overrides.get("experiment", experiment_node)))
    graph.add_node("critic", _wrap("critic", overrides.get("critic", critic_node)))
    graph.add_node("report", _wrap("report", overrides.get("report", report_node)))

    graph.add_edge(START, "research_lead")
    graph.add_edge("research_lead", "literature")
    graph.add_edge("literature", "data")
    graph.add_edge("data", "hypothesis")
    graph.add_edge("hypothesis", "experiment")
    graph.add_edge("experiment", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "hypothesis": "hypothesis",
            "report": "report",
        },
    )
    graph.add_edge("report", END)

    return graph.compile()


def run_research_pipeline(
    question: str,
    data_path: str,
    output_path: str | None = "report.md",
    provider_name: str = "auto",
    max_retries: int = 2,
    literature_topic: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> ResearchState:
    """Execute the full research workflow and return final state."""
    app = build_graph(progress_callback=progress_callback)
    initial_state: ResearchState = {
        "question": question,
        "literature_topic": literature_topic,
        "data_path": data_path,
        "output_path": output_path,
        "provider_name": provider_name,
        "retry_count": 0,
        "max_retries": max_retries,
        "critic_approved": False,
        "execution_log": [],
        "llm_usage": {},
    }
    return app.invoke(initial_state)
