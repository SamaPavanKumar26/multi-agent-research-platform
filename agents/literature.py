"""Literature agent: searches arXiv API (no key needed) with offline fallback."""

from __future__ import annotations

from typing import Any

from arxiv_client import search_arxiv
from state import ResearchState


def literature_node(state: ResearchState) -> dict[str, Any]:
    """Query arXiv for up to 5 possibly related papers without inventing citations."""
    topic = state.get("literature_topic")
    search_input = topic or state["question"]
    result = search_arxiv(search_input, max_results=5, is_topic=bool(topic))

    log = list(state.get("execution_log", []))
    log.append("literature")
    return {
        "literature_summary": {
            "status": result["status"],
            "query": result["query"],
            "cached": result["cached"],
            "papers": result["papers"],
            "citations": result["papers"],
            "summary": result["note"],
        },
        "execution_log": log,
    }
