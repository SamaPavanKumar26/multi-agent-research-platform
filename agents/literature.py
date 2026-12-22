"""Literature agent: returns an empty, clearly labelled placeholder (no invented citations)."""

from __future__ import annotations

from typing import Any

from state import ResearchState


def literature_node(state: ResearchState) -> dict[str, Any]:
    """Return an empty placeholder for literature review with zero invented citations."""
    log = list(state.get("execution_log", []))
    log.append("literature")
    return {
        "literature_summary": {
            "status": "placeholder",
            "citations": [],
            "summary": (
                "PLACEHOLDER: Literature search is not connected in Step 1. "
                "No external papers were queried and no citations were generated."
            ),
        },
        "execution_log": log,
    }
