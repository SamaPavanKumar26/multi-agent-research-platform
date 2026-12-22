"""Tests for Critic method-only rejection, retry accumulation, Holm correction, and retry cap."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from agents.critic import critic_node
from graph import build_graph, run_research_pipeline
from state import ResearchState


@pytest.fixture(autouse=True)
def mock_arxiv_for_retry_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agents.literature.search_arxiv",
        lambda q, **kw: {
            "status": "empty",
            "query": "all:test",
            "cached": False,
            "papers": [],
            "note": "Mocked offline empty response for retry tests.",
        },
    )


def test_flow_order_normal_run(tmp_path: Path) -> None:
    out_file = tmp_path / "report.md"
    final_state = run_research_pipeline(
        question="Does treatment improve outcome_score?",
        data_path="data/sample_study.csv",
        output_path=str(out_file),
    )
    assert final_state["execution_log"] == [
        "research_lead",
        "literature",
        "data",
        "hypothesis",
        "experiment",
        "critic",
        "report",
    ]
    assert final_state["retry_count"] == 0
    assert final_state["critic_approved"] is True
    assert out_file.exists()


def test_critic_approves_non_significant_p_values_and_rejects_only_method_errors() -> None:
    # p = 0.72 >= 0.05 must NOT trigger rejection
    non_sig_state: ResearchState = {
        "question": "Is there a difference?",
        "provider_name": "mock",
        "retry_count": 0,
        "hypotheses": [{"id": "H1", "test_type": "two_group"}],
        "experiment_results": [
            {
                "hypothesis_id": "H1",
                "status": "ok",
                "p_value": 0.72,
                "effect_size": 0.05,
                "effect_size_name": "Cohen's d",
            }
        ],
        "execution_log": [],
    }
    approved_out = critic_node(non_sig_state)
    assert approved_out["critic_approved"] is True
    assert approved_out["retry_count"] == 0

    # Method error (missing/invalid column error) MUST trigger rejection and increment retry_count
    method_err_state: ResearchState = {
        "question": "Is there a difference?",
        "provider_name": "mock",
        "retry_count": 0,
        "hypotheses": [{"id": "H1", "test_type": "two_group"}],
        "experiment_results": [
            {
                "hypothesis_id": "H1",
                "status": "error",
                "error": "Column(s) not found in dataset: bad_col.",
            }
        ],
        "execution_log": [],
    }
    rejected_out = critic_node(method_err_state)
    assert rejected_out["critic_approved"] is False
    assert rejected_out["retry_count"] == 1


def test_retry_limit_caps_at_two_and_keeps_all_tests_with_holm(tmp_path: Path) -> None:
    def always_reject_critic(state: ResearchState) -> dict[str, Any]:
        log = list(state.get("execution_log", []))
        log.append("critic")
        return {
            "critic_approved": False,
            "critic_feedback": "Forced methodological revision.",
            "retry_count": int(state.get("retry_count", 0)) + 1,
            "execution_log": log,
        }

    report_path = tmp_path / "report.md"
    app = build_graph(node_overrides={"critic": always_reject_critic})
    final_state = app.invoke(
        {
            "question": "Test retry cap and accumulation",
            "data_path": "data/sample_study.csv",
            "output_path": str(report_path),
            "provider_name": "mock",
            "retry_count": 0,
            "max_retries": 2,
            "critic_approved": False,
            "execution_log": [],
        }
    )

    log = final_state["execution_log"]
    assert log.count("hypothesis") == 3
    assert log.count("experiment") == 3
    assert log.count("critic") == 3
    assert log[-1] == "report"
    assert final_state["critic_approved"] is False

    # All tests from all 3 attempts (0, 1, 2) are retained and Holm-corrected
    results = final_state["experiment_results"]
    attempts = {r["attempt"] for r in results}
    assert attempts == {0, 1, 2}
    assert all(r.get("exploratory") is True for r in results)
    assert all("holm_p_value" in r for r in results if r["status"] == "ok")

    report_text = report_path.read_text(encoding="utf-8")
    assert "Attempt 0, Exploratory" in report_text
    assert "Attempt 1, Exploratory" in report_text
    assert "Attempt 2, Exploratory" in report_text
    assert "Holm-adjusted p" in report_text


def test_retry_once_then_approve(tmp_path: Path) -> None:
    critic_calls = {"count": 0}

    def reject_once_then_approve(state: ResearchState) -> dict[str, Any]:
        critic_calls["count"] += 1
        log = list(state.get("execution_log", []))
        log.append("critic")
        if critic_calls["count"] == 1:
            return {
                "critic_approved": False,
                "critic_feedback": "Please include additional cohort check.",
                "retry_count": int(state.get("retry_count", 0)) + 1,
                "execution_log": log,
            }
        return {
            "critic_approved": True,
            "critic_feedback": "Revision accepted.",
            "retry_count": int(state.get("retry_count", 0)),
            "execution_log": log,
        }

    app = build_graph(node_overrides={"critic": reject_once_then_approve})
    final_state = app.invoke(
        {
            "question": "Test single retry",
            "data_path": "data/sample_study.csv",
            "output_path": str(tmp_path / "report.md"),
            "provider_name": "mock",
            "retry_count": 0,
            "max_retries": 2,
            "critic_approved": False,
            "execution_log": [],
        }
    )

    log = final_state["execution_log"]
    assert log.count("hypothesis") == 2
    assert log.count("critic") == 2
    assert log[-1] == "report"
    assert final_state["retry_count"] == 1
    assert final_state["critic_approved"] is True
