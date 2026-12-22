"""Critic agent: reviews methodology only and increments retry_count on rejection."""

from __future__ import annotations

from typing import Any

from llm import get_llm_provider
from state import ResearchState


def critic_node(state: ResearchState) -> dict[str, Any]:
    """Evaluate methodology; increment retry_count when rejecting."""
    provider = get_llm_provider(state.get("provider_name", "mock"))
    current_retries = int(state.get("retry_count", 0))

    response = provider.generate(
        role="critic",
        prompt="Review methodology of hypotheses and statistical test results.",
        context={
            "question": state["question"],
            "hypotheses": state.get("hypotheses", []),
            "experiment_results": state.get("experiment_results", []),
            "retry_count": current_retries,
        },
    )
    approved = bool(response.get("approved", False))
    next_retry_count = current_retries if approved else current_retries + 1

    log = list(state.get("execution_log", []))
    log.append("critic")
    return {
        "critic_approved": approved,
        "critic_feedback": str(response.get("feedback", "")),
        "retry_count": next_retry_count,
        "execution_log": log,
    }
