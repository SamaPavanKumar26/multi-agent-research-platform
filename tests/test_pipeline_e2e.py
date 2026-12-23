"""End-to-end CLI, schema-agnostic hypothesis, and skip-reporting tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from agents.hypothesis import validate_hypotheses_columns
from arxiv_client import search_arxiv
from main import main

FIXTURE_XML = (Path(__file__).parent / "fixtures" / "arxiv_sample.xml").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def mock_arxiv_for_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agents.literature.search_arxiv",
        lambda q, **kw: search_arxiv(
            q,
            cache_dir=tmp_path / "arxiv_cache",
            min_interval_sec=0,
            fetch_fn=lambda u, t: FIXTURE_XML,
        ),
    )


def test_cli_generates_report_on_sample_study(tmp_path: Path) -> None:
    report_path = tmp_path / "report_study.md"
    exit_code = main(
        [
            "--question",
            "Does treatment improve outcome_score?",
            "--data",
            "data/sample_study.csv",
            "--output",
            str(report_path),
        ]
    )
    assert exit_code == 0
    content = report_path.read_text(encoding="utf-8")
    assert "# Multi-Agent Research Report" in content
    assert "## 2. Literature Review (arXiv API)" in content
    assert "possibly related" in content
    assert "Papers Retrieved:** 5" in content
    assert "Welch's t-test" in content
    assert "Holm-adjusted p" in content
    assert "0.0000" not in content
    assert "p < 0.0001" in content
    assert "Cohen's d, treatment minus control" in content
    assert "## Direct Answer" in content
    assert "randomly assigned" in content
    assert "Primary Hypothesis (Answers Research Question)" in content
    assert "Secondary Hypotheses (Exploratory)" in content
    assert "ID Columns Excluded from Analysis:** participant_id" in content
    assert "Exploratory" in content


def test_cli_works_on_second_csv_with_different_columns(tmp_path: Path) -> None:
    report_path = tmp_path / "report_ab.md"
    exit_code = main(
        [
            "--question",
            "Does variant B increase revenue_usd?",
            "--data",
            "data/ab_conversion.csv",
            "--output",
            str(report_path),
        ]
    )
    assert exit_code == 0
    content = report_path.read_text(encoding="utf-8")
    assert "B had higher mean revenue_usd than A" in content
    assert "95% CI [" in content
    assert "Cohen's d (B minus A)" in content
    assert "randomly assigned" in content
    assert "0.0000" not in content
    assert "ID Columns Excluded from Analysis:** session_id" in content


def test_hypothesis_column_validation_rejects_unknown_columns() -> None:
    bad_hyps = [
        {
            "id": "H1",
            "test_type": "two_group",
            "variables": {"group_col": "missing_group", "value_col": "revenue_usd"},
        }
    ]
    with pytest.raises(ValueError, match="missing_group"):
        validate_hypotheses_columns(bad_hyps, {"variant", "revenue_usd"})


def test_skipped_test_reason_appears_in_report(tmp_path: Path) -> None:
    # Create a CSV where numeric outcome is constant -> two_group & correlation/OLS skipped
    csv_path = tmp_path / "constant_data.csv"
    df = pd.DataFrame(
        {
            "segment": ["x", "x", "x", "y", "y", "y"],
            "metric": [42.0, 42.0, 42.0, 42.0, 42.0, 42.0],
        }
    )
    df.to_csv(csv_path, index=False)

    report_path = tmp_path / "report_const.md"
    exit_code = main(
        [
            "--question",
            "Check constant data handling",
            "--data",
            str(csv_path),
            "--output",
            str(report_path),
        ]
    )
    assert exit_code == 0
    content = report_path.read_text(encoding="utf-8")
    assert "No executable test specified" in content or "Constant" in content


def test_missing_rows_dropped_count_appears_in_report(tmp_path: Path) -> None:
    csv_path = tmp_path / "with_missing.csv"
    df = pd.DataFrame(
        {
            "arm": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "score": [10.0, 11.0, None, 12.0, 20.0, 21.0, 22.0, None],
        }
    )
    df.to_csv(csv_path, index=False)

    report_path = tmp_path / "report_missing.md"
    exit_code = main(
        [
            "--question",
            "Check missing row dropping",
            "--data",
            str(csv_path),
            "--output",
            str(report_path),
        ]
    )
    assert exit_code == 0
    content = report_path.read_text(encoding="utf-8")
    assert "dropped 2 incomplete row(s)" in content
    assert "[SMALL-SAMPLE WARNING]" in content


def test_confounded_dataset_direct_answer_shows_difference_disappears(tmp_path: Path) -> None:
    csv_path = tmp_path / "confounded.csv"
    df = pd.DataFrame(
        {
            "group": ["ctrl"] * 10 + ["treat"] * 10,
            "pre_score": [10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
            + [40, 42, 44, 46, 48, 50, 52, 54, 56, 58],
            "post_score": [10.4, 11.7, 14.3, 15.8, 18.2, 19.9, 22.1, 23.8, 26.2, 27.9]
            + [40.2, 41.9, 44.1, 45.8, 48.2, 49.9, 52.1, 53.9, 56.2, 57.8],
        }
    )
    df.to_csv(csv_path, index=False)

    report_path = tmp_path / "report_confounded.md"
    exit_code = main(
        [
            "--question",
            "Does treat improve post_score?",
            "--data",
            str(csv_path),
            "--output",
            str(report_path),
        ]
    )
    assert exit_code == 0
    content = report_path.read_text(encoding="utf-8")
    assert "**Raw:**" in content
    assert "**Baseline-adjusted (pre_score):**" in content
    assert "disappears after adjusting for baseline covariates" in content
    assert "Baseline Imbalance Warning" in content
