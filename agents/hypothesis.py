"""Hypothesis agent: formulates or refines testable hypotheses from data profile."""

from __future__ import annotations

from typing import Any

from llm import get_llm_provider
from state import ResearchState


def _extract_referenced_columns(hypothesis: dict[str, Any]) -> list[str]:
    vars_dict = hypothesis.get("variables", {})
    cols: list[str] = []
    for val in vars_dict.values():
        if isinstance(val, str):
            cols.append(val)
        elif isinstance(val, list):
            cols.extend(str(item) for item in val)
    return cols


def validate_hypotheses_columns(
    hypotheses: list[dict[str, Any]],
    valid_columns: set[str],
) -> list[dict[str, Any]]:
    """Validate that all column names in hypotheses exist in data_profile."""
    validated: list[dict[str, Any]] = []
    for hyp in hypotheses:
        refs = _extract_referenced_columns(hyp)
        unknown = [c for c in refs if c not in valid_columns]
        if unknown:
            raise ValueError(
                f"Hypothesis {hyp.get('id', '?')} references unknown column(s): {', '.join(unknown)}"
            )
        validated.append(hyp)
    return validated


def hypothesis_node(state: ResearchState) -> dict[str, Any]:
    """Generate testable hypotheses strictly from data_profile."""
    profile = state.get("data_profile", {})
    valid_columns = set(profile.get("columns", []))
    retry_count = int(state.get("retry_count", 0))

    provider = get_llm_provider(state.get("provider_name", "auto"))
    response = provider.generate(
        role="hypothesis",
        prompt=state["question"],
        context={
            "question": state["question"],
            "data_profile": profile,
            "retry_count": retry_count,
            "critic_feedback": state.get("critic_feedback", ""),
        },
    )
    meta = response.pop("_llm_meta", {"provider": "mock", "model": "mock", "fallback_reason": None})
    usage = dict(state.get("llm_usage", {}))
    usage["hypothesis"] = meta

    hypotheses = validate_hypotheses_columns(response.get("hypotheses", []), valid_columns)

    log = list(state.get("execution_log", []))
    log.append("hypothesis")
    return {
        "hypotheses": hypotheses,
        "execution_log": log,
        "llm_usage": usage,
    }
