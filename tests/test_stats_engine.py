"""Unit tests for stats_engine (primary tests, validation, skipping, effect sizes, Holm)."""

from __future__ import annotations

import pandas as pd
import pytest

from stats_engine import (
    apply_holm_correction,
    profile_dataset,
    run_anova_test,
    run_chi_square,
    run_correlation,
    run_ols_regression,
    run_two_group_test,
)


def test_profile_dataset() -> None:
    df = pd.DataFrame(
        {
            "segment": ["a", "a", "b", "b"],
            "metric": [10.0, 20.0, 30.0, None],
            "const_col": [5.0, 5.0, 5.0, 5.0],
        }
    )
    profile = profile_dataset(df)
    assert profile["n_rows"] == 4
    assert profile["n_columns"] == 3
    assert profile["numeric_columns"] == ["metric", "const_col"]
    assert profile["categorical_columns"] == ["segment"]
    assert profile["numeric_summary"]["metric"]["count"] == 3
    assert profile["numeric_summary"]["metric"]["missing"] == 1
    assert profile["numeric_summary"]["metric"]["is_constant"] is False
    assert profile["numeric_summary"]["const_col"]["is_constant"] is True


def test_two_group_uses_welch_ci_direction_and_cohens_d() -> None:
    df = pd.DataFrame(
        {
            "arm": ["ctrl"] * 10 + ["treat"] * 10,
            "val": [10, 11, 9, 10, 12, 11, 9, 10, 11, 10]
            + [20, 21, 19, 20, 22, 21, 19, 20, 21, 20],
        }
    )
    res = run_two_group_test(df, "arm", "val")
    assert res["status"] == "ok"
    assert res["primary_test"] == "Welch's t-test"
    assert res["n_total"] == 20
    assert res["p_value"] < 1e-8
    assert res["effect_size_name"] == "Cohen's d"
    assert res["effect_size_direction"] == "treat minus ctrl"
    assert res["effect_size"] > 0
    assert res["difference"] == pytest.approx(10.0)
    assert res["ci_95_low"] < 10.0 < res["ci_95_high"]
    assert "small_sample_warning" not in res


def test_id_columns_excluded_from_profile_analysis() -> None:
    df = pd.DataFrame(
        {
            "session_id": [f"S{i}" for i in range(12)],
            "user_id": list(range(100, 112)),
            "variant": ["A"] * 6 + ["B"] * 6,
            "revenue": [10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25],
        }
    )
    profile = profile_dataset(df)
    assert "session_id" in profile["id_columns"]
    assert "user_id" in profile["id_columns"]
    assert "session_id" not in profile["categorical_columns"]
    assert "user_id" not in profile["numeric_columns"]


def test_small_sample_warning_triggered() -> None:
    df = pd.DataFrame(
        {
            "arm": ["A"] * 6 + ["B"] * 6,
            "val": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        }
    )
    res = run_two_group_test(df, "arm", "val")
    assert res["status"] == "ok"
    assert "small_sample_warning" in res


def test_anova_reports_eta_squared() -> None:
    df = pd.DataFrame(
        {
            "tier": ["a", "a", "a", "b", "b", "b", "c", "c", "c"],
            "val": [10.0, 11.0, 12.0, 20.0, 21.0, 22.0, 30.0, 31.0, 32.0],
        }
    )
    res = run_anova_test(df, "tier", "val")
    assert res["status"] == "ok"
    assert res["primary_test"] == "One-way ANOVA"
    assert res["p_value"] < 1e-4
    assert res["effect_size_name"] == "eta-squared"
    assert res["effect_size"] > 0.9


def test_correlation_and_ols_report_effect_sizes() -> None:
    df = pd.DataFrame(
        {
            "x1": [1, 2, 3, 4, 5, 6, 7, 8],
            "x2": [2, 1, 4, 3, 6, 5, 8, 7],
        }
    )
    df["y"] = 3.0 + 2.0 * df["x1"] - 1.0 * df["x2"] + [0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.02, -0.02]

    corr = run_correlation(df, "x1", "x2")
    assert corr["status"] == "ok"
    assert corr["effect_size_name"] == "Pearson r"
    assert corr["effect_size"] is not None

    ols = run_ols_regression(df, "y", ["x1", "x2"])
    assert ols["status"] == "ok"
    assert ols["effect_size_name"] == "R-squared"
    assert ols["effect_size"] > 0.999


def test_chi_square_reports_cramers_v() -> None:
    df = pd.DataFrame(
        {
            "arm": ["treat"] * 20 + ["ctrl"] * 20,
            "flag": ["yes"] * 18 + ["no"] * 2 + ["yes"] * 4 + ["no"] * 16,
        }
    )
    res = run_chi_square(df, "arm", "flag")
    assert res["status"] == "ok"
    assert res["effect_size_name"] == "Cramer's V"
    assert res["effect_size"] > 0.5
    assert res["p_value"] < 1e-4


def test_column_validation_returns_error() -> None:
    df = pd.DataFrame({"a": ["x", "y", "x", "y", "x", "y"], "b": [1, 2, 3, 4, 5, 6]})
    res = run_two_group_test(df, "nonexistent_col", "b")
    assert res["status"] == "error"
    assert "nonexistent_col" in res["error"]


def test_partial_missing_values_drop_incomplete_rows_and_report_count() -> None:
    df = pd.DataFrame(
        {
            "grp": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "val": [10.0, 11.0, None, 12.0, 20.0, 21.0, 22.0, None],
        }
    )
    res = run_two_group_test(df, "grp", "val")
    assert res["status"] == "ok"
    assert res["n_total"] == 6
    assert res["n_dropped"] == 2
    assert res["p_value"] < 0.01


def test_skip_missing_values_constant_small_groups_and_low_expected() -> None:
    # 1. Too little data remains after dropping incomplete rows
    df_missing = pd.DataFrame(
        {
            "grp": ["a", "a", "a", "b", "b", "b"],
            "val": [1.0, None, None, None, None, 2.0],
        }
    )
    r_missing = run_two_group_test(df_missing, "grp", "val")
    assert r_missing["status"] == "skipped"
    assert r_missing["n_dropped"] == 4
    assert "too little" in r_missing["skip_reason"].lower()

    # 2. Constant column (zero variance)
    df_const = pd.DataFrame(
        {
            "grp": ["a", "a", "a", "b", "b", "b"],
            "val": [7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
        }
    )
    r_const = run_two_group_test(df_const, "grp", "val")
    assert r_const["status"] == "skipped"
    assert "constant" in r_const["skip_reason"].lower()

    # 3. Small group (n < 3)
    df_small = pd.DataFrame(
        {
            "grp": ["a", "a", "b", "b", "b", "b"],
            "val": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    r_small = run_two_group_test(df_small, "grp", "val")
    assert r_small["status"] == "skipped"
    assert "small group" in r_small["skip_reason"].lower()

    # 4. Low chi-square expected cell counts (< 5)
    df_low_exp = pd.DataFrame(
        {
            "c1": ["x", "x", "x", "y", "y", "y"],
            "c2": ["u", "v", "v", "u", "u", "v"],
        }
    )
    r_chi = run_chi_square(df_low_exp, "c1", "c2")
    assert r_chi["status"] == "skipped"
    assert "expected" in r_chi["skip_reason"].lower()


def test_holm_correction() -> None:
    results = [
        {"status": "ok", "p_value": 0.01},
        {"status": "ok", "p_value": 0.04},
        {"status": "skipped", "skip_reason": "Constant"},
    ]
    corrected = apply_holm_correction(results)
    assert corrected[0]["holm_p_value"] == pytest.approx(0.02)
    assert corrected[1]["holm_p_value"] == pytest.approx(0.04)
    assert corrected[0]["exploratory"] is True
    assert "holm_p_value" not in corrected[2]


def test_confounded_baseline_imbalance_and_ols_adjustment_with_holm() -> None:
    # Treatment group starts much higher on prior_score, but treatment has ~0 true effect
    df = pd.DataFrame(
        {
            "arm": ["control"] * 12 + ["treatment"] * 12,
            "prior_score": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
            + [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
            "outcome": [10.2, 10.8, 12.1, 12.9, 14.3, 14.7, 16.2, 16.8, 18.1, 18.9, 20.2, 20.8]
            + [30.1, 31.2, 31.9, 33.1, 33.8, 35.2, 35.9, 37.1, 37.8, 39.2, 39.9, 41.1],
        }
    )
    res = run_two_group_test(df, "arm", "outcome")
    assert res["status"] == "ok"
    # Raw difference is large and significant
    assert res["p_value"] < 0.0001
    # Baseline imbalance detected (|SMD| > 0.25)
    assert "baseline_imbalance_warning" in res
    assert res["baseline_imbalance"][0]["column"] == "prior_score"
    assert res["baseline_imbalance"][0]["imbalanced"] is True
    assert abs(res["baseline_imbalance"][0]["smd"]) > 0.25
    # Adjusted OLS difference disappears (near 0, p >= 0.05)
    adj = res["baseline_adjusted"]
    assert abs(adj["adjusted_difference"]) < 1.0
    assert adj["p_value"] >= 0.05
    assert adj["ci_95_low"] < 0.0 < adj["ci_95_high"]

    # Both primary and adjusted p-values are included in Holm correction
    corrected = apply_holm_correction([res])
    assert corrected[0]["holm_p_value"] == pytest.approx(min(1.0, 2 * res["p_value"]))
    assert corrected[0]["baseline_adjusted"]["holm_p_value"] == pytest.approx(adj["p_value"])


def test_extreme_outlier_warning_retains_rows() -> None:
    df = pd.DataFrame(
        {
            "arm": ["a"] * 10 + ["b"] * 10,
            "val": [10, 11, 10, 11, 10, 11, 10, 11, 10, 11]
            + [20, 21, 20, 21, 20, 21, 20, 21, 20, 500],
        }
    )
    res = run_two_group_test(df, "arm", "val")
    assert res["status"] == "ok"
    assert res["n_total"] == 20  # Outlier retained, not removed
    assert "outlier_warning" in res
    assert "3 x IQR" in res["outlier_warning"]
