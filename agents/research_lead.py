"""Research Lead agent: frames the research question and initializes the plan."""

from __future__ import annotations

from typing import Any

from llm import get_llm_provider
from state import ResearchState


def research_lead_node(state: ResearchState) -> dict[str, Any]:
    """Create the initial research plan and initialize loop counters."""
    provider = get_llm_provider(state.get("provider_name", "auto"))
    question = state["question"]
    lead_plan = provider.generate(
        role="research_lead",
        prompt=question,
        context={"question": question},
    )
    meta = lead_plan.pop("_llm_meta", {"provider": "mock", "model": "mock", "fallback_reason": None})
    usage = dict(state.get("llm_usage", {}))
    usage["research_lead"] = meta

    log = list(state.get("execution_log", []))
    log.append("research_lead")
    return {
        "lead_plan": lead_plan,
        "retry_count": state.get("retry_count", 0),
        "max_retries": state.get("max_retries", 2),
        "critic_approved": False,
        "execution_log": log,
        "llm_usage": usage,
    }
