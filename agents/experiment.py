"""Experiment agent: executes one primary statistical test per hypothesis."""

from __future__ import annotations

from typing import Any

import pandas as pd

from state import ResearchState
from stats_engine import apply_holm_correction, execute_hypothesis_test


def experiment_node(state: ResearchState) -> dict[str, Any]:
    """Run current hypotheses and accumulate all tests across retries with Holm correction."""
    df = pd.read_csv(state["data_path"])
    hypotheses = state.get("hypotheses", [])
    attempt = int(state.get("retry_count", 0))

    prior_results = list(state.get("experiment_results", []))
    new_results: list[dict[str, Any]] = []
    for hyp in hypotheses:
        res = execute_hypothesis_test(df, hyp)
        res["attempt"] = attempt
        res["role"] = hyp.get("role", "secondary")
        res["answers_question"] = bool(hyp.get("answers_question", False))
        new_results.append(res)

    all_results = apply_holm_correction(prior_results + new_results)

    log = list(state.get("execution_log", []))
    log.append("experiment")
    return {
        "experiment_results": all_results,
        "execution_log": log,
    }
