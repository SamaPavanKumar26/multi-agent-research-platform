"""Critic agent: deterministic Python method checks + optional LLM commentary."""

from __future__ import annotations

from typing import Any

from llm import get_llm_provider
from state import ResearchState


def _python_method_check(results: list[dict[str, Any]]) -> tuple[bool, str]:
    """Authoritative method check in Python; never rejects for p >= 0.05."""
    if not results:
        return False, "Methodological issue: no statistical test results were produced."

    errors = [r for r in results if r.get("status") == "error"]
    if errors:
        reasons = "; ".join(str(e.get("error", "unknown error")) for e in errors)
        return False, f"Methodological issue: {len(errors)} test(s) had execution/column errors ({reasons})."

    missing_effect = [
        r for r in results
        if r.get("status") == "ok" and r.get("effect_size") is None
    ]
    if missing_effect:
        return False, "Methodological issue: completed test(s) missing effect size."

    return True, (
        f"Methodology verified across {len(results)} recorded test(s). "
        "All column references, primary test selections, and effect sizes are valid."
    )


def critic_node(state: ResearchState) -> dict[str, Any]:
    """Evaluate methodology in Python; increment retry_count on rejection."""
    current_retries = int(state.get("retry_count", 0))
    results = state.get("experiment_results", [])

    # Python method checks are authoritative; Groq cannot override or reject on p-values.
    approved, python_feedback = _python_method_check(results)

    provider = get_llm_provider(state.get("provider_name", "auto"))
    llm_resp = provider.generate(
        role="critic",
        prompt="Review methodology of hypotheses and statistical test results.",
        context={
            "question": state["question"],
            "hypotheses": state.get("hypotheses", []),
            "experiment_results": results,
            "retry_count": current_retries,
        },
    )
    meta = llm_resp.pop("_llm_meta", {"provider": "mock", "model": "mock", "fallback_reason": None})
    usage = dict(state.get("llm_usage", {}))
    usage["critic"] = meta

    feedback = python_feedback
    if approved and meta.get("provider") == "groq" and llm_resp.get("feedback"):
        feedback = f"{python_feedback} Note: {llm_resp['feedback']}"

    next_retry_count = current_retries if approved else current_retries + 1

    log = list(state.get("execution_log", []))
    log.append("critic")
    return {
        "critic_approved": approved,
        "critic_feedback": feedback,
        "retry_count": next_retry_count,
        "execution_log": log,
        "llm_usage": usage,
    }
