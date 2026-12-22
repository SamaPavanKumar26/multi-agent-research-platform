"""Pure statistical computation engine using pandas, SciPy, and statsmodels.

All numeric statistics in the platform are computed here—never by the LLM.
Each hypothesis uses one primary pre-specified test, validates column names,
skips invalid/underpowered inputs with explicit reasons, computes an effect
size alongside every p-value, and supports Holm-Bonferroni correction across
all tests accumulated in a run.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import statsmodels.api as sm
from scipy import stats


MIN_OBSERVATIONS = 3
MIN_GROUP_SIZE = 3
MIN_CHI2_EXPECTED = 5.0
SMALL_SAMPLE_TOTAL = 20
SMALL_SAMPLE_GROUP = 10


def _is_id_column(df: pd.DataFrame, col: str) -> bool:
    """Detect identifier columns by name pattern or 100% uniqueness."""
    lower = str(col).strip().lower()
    if lower == "id" or lower.endswith("_id") or lower.startswith("id_"):
        return True
    series = df[col].dropna()
    if len(series) >= 10 and series.nunique() == len(series):
        if pd.api.types.is_integer_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            return True
    return False


def _safe_float(value: Any) -> float | None:
    """Convert numeric value to plain Python float, or None if NaN/inf."""
    if value is None:
        return None
    f = float(value)
    return None if (math.isnan(f) or math.isinf(f)) else f


def _validate_columns(df: pd.DataFrame, cols: list[str]) -> str | None:
    """Return an error/skip reason if any requested column is missing from df."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return f"Column(s) not found in dataset: {', '.join(missing)}."
    return None


def _check_missing_and_constant(
    df: pd.DataFrame,
    numeric_cols: list[str],
    all_cols: list[str],
) -> tuple[pd.DataFrame, int, str | None]:
    """Drop incomplete rows, count dropped rows, and skip only if too little data or constant."""
    n_total = len(df)
    if n_total == 0:
        return df, 0, "Dataset is empty (0 rows)."

    subset = df[all_cols].dropna()
    n_dropped = int(n_total - len(subset))
    if len(subset) < MIN_OBSERVATIONS:
        return subset, n_dropped, (
            f"Too little non-missing data remains after dropping {n_dropped} incomplete row(s) "
            f"({len(subset)} < {MIN_OBSERVATIONS})."
        )

    for col in numeric_cols:
        series = subset[col].astype(float)
        if series.nunique() <= 1 or float(series.std(ddof=1)) == 0.0:
            return subset, n_dropped, f"Constant column (zero variance): '{col}'."

    return subset, n_dropped, None


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute schema, missingness, and summary statistics for a DataFrame."""
    id_cols = [c for c in df.columns if _is_id_column(df, c)]
    analysis_cols = [c for c in df.columns if c not in id_cols]
    numeric_cols = df[analysis_cols].select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in analysis_cols if c not in numeric_cols]

    numeric_summary: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            numeric_summary[col] = {
                "count": 0,
                "missing": int(df[col].isna().sum()),
                "is_constant": True,
            }
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        std_val = _safe_float(series.std(ddof=1))
        numeric_summary[col] = {
            "count": int(series.count()),
            "missing": int(df[col].isna().sum()),
            "mean": _safe_float(series.mean()),
            "std": std_val,
            "median": _safe_float(series.median()),
            "iqr": _safe_float(q3 - q1),
            "min": _safe_float(series.min()),
            "max": _safe_float(series.max()),
            "is_constant": bool(series.nunique() <= 1 or (std_val is not None and std_val == 0.0)),
        }

    categorical_summary: dict[str, dict[str, Any]] = {}
    for col in categorical_cols:
        series = df[col].dropna().astype(str)
        counts = series.value_counts().head(10).to_dict()
        categorical_summary[col] = {
            "count": int(series.count()),
            "missing": int(df[col].isna().sum()),
            "unique_count": int(series.nunique()),
            "top_values": {str(k): int(v) for k, v in counts.items()},
        }

    return {
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "id_columns": [str(c) for c in id_cols],
        "dtypes": {str(c): str(dt) for c, dt in df.dtypes.items()},
        "numeric_columns": [str(c) for c in numeric_cols],
        "categorical_columns": [str(c) for c in categorical_cols],
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
    }


def run_two_group_test(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> dict[str, Any]:
    """Run Welch's t-test (default primary test for two groups) and Cohen's d."""
    col_err = _validate_columns(df, [group_col, value_col])
    if col_err:
        return {"test_type": "two_group", "status": "error", "error": col_err}

    subset, n_dropped, skip_reason = _check_missing_and_constant(
        df, numeric_cols=[value_col], all_cols=[group_col, value_col]
    )
    if skip_reason:
        return {"test_type": "two_group", "status": "skipped", "n_dropped": n_dropped, "skip_reason": skip_reason}

    levels = subset[group_col].astype(str).unique().tolist()
    if len(levels) != 2:
        return {
            "test_type": "two_group",
            "status": "skipped",
            "n_dropped": n_dropped,
            "skip_reason": f"Expected exactly 2 groups in '{group_col}', found {len(levels)}.",
        }

    g1_name, g2_name = sorted(levels)
    g1 = subset.loc[subset[group_col].astype(str) == g1_name, value_col].astype(float)
    g2 = subset.loc[subset[group_col].astype(str) == g2_name, value_col].astype(float)

    if len(g1) < MIN_GROUP_SIZE or len(g2) < MIN_GROUP_SIZE:
        return {
            "test_type": "two_group",
            "status": "skipped",
            "n_dropped": n_dropped,
            "skip_reason": (
                f"Small group size in '{group_col}': "
                f"{g1_name}={len(g1)}, {g2_name}={len(g2)} (minimum {MIN_GROUP_SIZE})."
            ),
        }

    w_stat, p_welch = stats.ttest_ind(g1, g2, equal_var=False)

    n1, n2 = len(g1), len(g2)
    m1, m2 = float(g1.mean()), float(g2.mean())
    s1, s2 = float(g1.std(ddof=1)), float(g2.std(ddof=1))

    # Direction: g2_name minus g1_name (e.g., B minus A, treatment minus control)
    diff = m2 - m1
    se1_sq = (s1**2) / n1
    se2_sq = (s2**2) / n2
    se_diff = math.sqrt(se1_sq + se2_sq)
    if se_diff > 0 and n1 > 1 and n2 > 1:
        welch_df = ((se1_sq + se2_sq) ** 2) / ((se1_sq**2) / (n1 - 1) + (se2_sq**2) / (n2 - 1))
        t_crit = float(stats.t.ppf(0.975, df=welch_df))
        ci_low = diff - t_crit * se_diff
        ci_high = diff + t_crit * se_diff
    else:
        ci_low, ci_high = diff, diff

    pooled_sd = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    cohens_d = diff / pooled_sd if pooled_sd > 0 else 0.0

    small_warn = None
    if (n1 + n2) < SMALL_SAMPLE_TOTAL or min(n1, n2) < SMALL_SAMPLE_GROUP:
        small_warn = (
            f"Small-sample warning: n_total={n1 + n2} (threshold {SMALL_SAMPLE_TOTAL}), "
            f"min group n={min(n1, n2)} (threshold {SMALL_SAMPLE_GROUP}); interpret with caution."
        )

    out: dict[str, Any] = {
        "test_type": "two_group",
        "primary_test": "Welch's t-test",
        "status": "ok",
        "group_col": group_col,
        "value_col": value_col,
        "groups": {
            g1_name: {"n": int(n1), "mean": _safe_float(m1), "std": _safe_float(s1)},
            g2_name: {"n": int(n2), "mean": _safe_float(m2), "std": _safe_float(s2)},
        },
        "difference_direction": f"{g2_name} minus {g1_name}",
        "difference": _safe_float(diff),
        "ci_95_low": _safe_float(ci_low),
        "ci_95_high": _safe_float(ci_high),
        "higher_group": g2_name if diff >= 0 else g1_name,
        "lower_group": g1_name if diff >= 0 else g2_name,
        "statistic_name": "t",
        "statistic": _safe_float(w_stat),
        "p_value": _safe_float(p_welch),
        "effect_size_name": "Cohen's d",
        "effect_size_direction": f"{g2_name} minus {g1_name}",
        "effect_size": _safe_float(cohens_d),
        "n_total": int(n1 + n2),
        "n_dropped": n_dropped,
    }
    if small_warn:
        out["small_sample_warning"] = small_warn
    return out


def run_anova_test(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> dict[str, Any]:
    """Run one-way ANOVA (primary test) with eta-squared effect size."""
    col_err = _validate_columns(df, [group_col, value_col])
    if col_err:
        return {"test_type": "anova", "status": "error", "error": col_err}

    subset, n_dropped, skip_reason = _check_missing_and_constant(
        df, numeric_cols=[value_col], all_cols=[group_col, value_col]
    )
    if skip_reason:
        return {"test_type": "anova", "status": "skipped", "n_dropped": n_dropped, "skip_reason": skip_reason}

    grouped = {
        str(k): grp[value_col].astype(float)
        for k, grp in subset.groupby(subset[group_col].astype(str))
    }
    if len(grouped) < 2:
        return {
            "test_type": "anova",
            "status": "skipped",
            "skip_reason": f"Need at least 2 groups in '{group_col}', found {len(grouped)}.",
        }

    small_groups = {k: len(v) for k, v in grouped.items() if len(v) < MIN_GROUP_SIZE}
    if small_groups:
        return {
            "test_type": "anova",
            "status": "skipped",
            "skip_reason": f"Small group size (< {MIN_GROUP_SIZE}) in '{group_col}': {small_groups}.",
        }

    arrays = list(grouped.values())
    f_stat, p_anova = stats.f_oneway(*arrays)

    # Eta-squared = SS_between / SS_total
    all_vals = subset[value_col].astype(float)
    grand_mean = float(all_vals.mean())
    ss_total = float(((all_vals - grand_mean) ** 2).sum())
    ss_between = sum(len(v) * (float(v.mean()) - grand_mean) ** 2 for v in arrays)
    eta_sq = ss_between / ss_total if ss_total > 0 else 0.0

    n_total = int(sum(len(v) for v in arrays))
    min_grp = min(len(v) for v in arrays)
    out: dict[str, Any] = {
        "test_type": "anova",
        "primary_test": "One-way ANOVA",
        "status": "ok",
        "group_col": group_col,
        "value_col": value_col,
        "group_summaries": {
            k: {"n": int(len(v)), "mean": _safe_float(v.mean()), "std": _safe_float(v.std(ddof=1))}
            for k, v in grouped.items()
        },
        "statistic_name": "F",
        "statistic": _safe_float(f_stat),
        "p_value": _safe_float(p_anova),
        "effect_size_name": "eta-squared",
        "effect_size": _safe_float(eta_sq),
        "n_total": n_total,
        "n_dropped": n_dropped,
    }
    if n_total < SMALL_SAMPLE_TOTAL or min_grp < SMALL_SAMPLE_GROUP:
        out["small_sample_warning"] = (
            f"Small-sample warning: n_total={n_total} (threshold {SMALL_SAMPLE_TOTAL}), "
            f"min group n={min_grp} (threshold {SMALL_SAMPLE_GROUP}); interpret with caution."
        )
    return out


def run_correlation(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
) -> dict[str, Any]:
    """Compute Pearson r (primary test) with p-value and r effect size."""
    col_err = _validate_columns(df, [col_x, col_y])
    if col_err:
        return {"test_type": "correlation", "status": "error", "error": col_err}

    subset, n_dropped, skip_reason = _check_missing_and_constant(
        df, numeric_cols=[col_x, col_y], all_cols=[col_x, col_y]
    )
    if skip_reason:
        return {"test_type": "correlation", "status": "skipped", "n_dropped": n_dropped, "skip_reason": skip_reason}

    x = subset[col_x].astype(float)
    y = subset[col_y].astype(float)
    pearson_r, p_pearson = stats.pearsonr(x, y)

    n_total = int(len(subset))
    out: dict[str, Any] = {
        "test_type": "correlation",
        "primary_test": "Pearson correlation",
        "status": "ok",
        "col_x": col_x,
        "col_y": col_y,
        "n_total": n_total,
        "n_dropped": n_dropped,
        "statistic_name": "r",
        "statistic": _safe_float(pearson_r),
        "p_value": _safe_float(p_pearson),
        "effect_size_name": "Pearson r",
        "effect_size": _safe_float(pearson_r),
    }
    if n_total < SMALL_SAMPLE_TOTAL:
        out["small_sample_warning"] = (
            f"Small-sample warning: n_total={n_total} (< {SMALL_SAMPLE_TOTAL}); interpret with caution."
        )
    return out


def run_ols_regression(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
) -> dict[str, Any]:
    """Fit an OLS linear regression model using statsmodels (primary F-test + R^2)."""
    all_cols = [target_col] + list(feature_cols)
    col_err = _validate_columns(df, all_cols)
    if col_err:
        return {"test_type": "ols_regression", "status": "error", "error": col_err}

    subset, n_dropped, skip_reason = _check_missing_and_constant(
        df, numeric_cols=all_cols, all_cols=all_cols
    )
    if skip_reason:
        return {"test_type": "ols_regression", "status": "skipped", "n_dropped": n_dropped, "skip_reason": skip_reason}

    if len(subset) <= len(feature_cols) + 1:
        return {
            "test_type": "ols_regression",
            "status": "skipped",
            "n_dropped": n_dropped,
            "skip_reason": "Insufficient observations relative to number of predictors.",
        }

    y = subset[target_col].astype(float)
    x = sm.add_constant(subset[feature_cols].astype(float), has_constant="add")
    model = sm.OLS(y, x).fit()

    coefficients = {
        str(name): {
            "estimate": _safe_float(model.params[name]),
            "std_err": _safe_float(model.bse[name]),
            "t_value": _safe_float(model.tvalues[name]),
            "p_value": _safe_float(model.pvalues[name]),
        }
        for name in model.params.index
    }

    n_total = int(model.nobs)
    out: dict[str, Any] = {
        "test_type": "ols_regression",
        "primary_test": "OLS Linear Regression (F-test)",
        "status": "ok",
        "target_col": target_col,
        "feature_cols": list(feature_cols),
        "n_total": n_total,
        "n_dropped": n_dropped,
        "statistic_name": "F",
        "statistic": _safe_float(model.fvalue),
        "p_value": _safe_float(model.f_pvalue),
        "r_squared": _safe_float(model.rsquared),
        "adj_r_squared": _safe_float(model.rsquared_adj),
        "effect_size_name": "R-squared",
        "effect_size": _safe_float(model.rsquared),
        "coefficients": coefficients,
    }
    if n_total < SMALL_SAMPLE_TOTAL:
        out["small_sample_warning"] = (
            f"Small-sample warning: n_total={n_total} (< {SMALL_SAMPLE_TOTAL}); interpret with caution."
        )
    return out


def run_chi_square(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
) -> dict[str, Any]:
    """Run Pearson's chi-square test of independence with Cramer's V effect size."""
    col_err = _validate_columns(df, [col_a, col_b])
    if col_err:
        return {"test_type": "chi_square", "status": "error", "error": col_err}

    subset, n_dropped, skip_reason = _check_missing_and_constant(
        df, numeric_cols=[], all_cols=[col_a, col_b]
    )
    if skip_reason:
        return {"test_type": "chi_square", "status": "skipped", "n_dropped": n_dropped, "skip_reason": skip_reason}

    table = pd.crosstab(subset[col_a].astype(str), subset[col_b].astype(str))
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {
            "test_type": "chi_square",
            "status": "skipped",
            "n_dropped": n_dropped,
            "skip_reason": "Constant or single-level categorical column (table < 2x2).",
        }

    chi2, p_val, dof, expected = stats.chi2_contingency(table)
    min_expected = float(expected.min())
    if min_expected < MIN_CHI2_EXPECTED:
        return {
            "test_type": "chi_square",
            "status": "skipped",
            "n_dropped": n_dropped,
            "skip_reason": (
                f"Low chi-square expected cell count "
                f"(min expected = {min_expected:.2f} < {MIN_CHI2_EXPECTED:.0f})."
            ),
        }

    n_obs = len(subset)
    min_dim = min(table.shape[0] - 1, table.shape[1] - 1)
    cramers_v = math.sqrt(float(chi2) / (n_obs * min_dim)) if (n_obs > 0 and min_dim > 0) else 0.0

    out: dict[str, Any] = {
        "test_type": "chi_square",
        "primary_test": "Chi-square test of independence",
        "status": "ok",
        "col_a": col_a,
        "col_b": col_b,
        "n_total": int(n_obs),
        "n_dropped": n_dropped,
        "statistic_name": "chi2",
        "statistic": _safe_float(chi2),
        "dof": int(dof),
        "p_value": _safe_float(p_val),
        "effect_size_name": "Cramer's V",
        "effect_size": _safe_float(cramers_v),
    }
    if n_obs < SMALL_SAMPLE_TOTAL:
        out["small_sample_warning"] = (
            f"Small-sample warning: n_total={n_obs} (< {SMALL_SAMPLE_TOTAL}); interpret with caution."
        )
    return out


def apply_holm_correction(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply Holm-Bonferroni correction across all valid tests in results."""
    valid_indices = [
        i for i, r in enumerate(results)
        if r.get("status") == "ok" and isinstance(r.get("p_value"), (int, float))
    ]
    m = len(valid_indices)
    if m == 0:
        return [dict(r) for r in results]

    sorted_pairs = sorted(valid_indices, key=lambda idx: float(results[idx]["p_value"]))
    adjusted: dict[int, float] = {}
    running_max = 0.0
    for rank, idx in enumerate(sorted_pairs):
        raw_p = float(results[idx]["p_value"])
        adj_p = min(1.0, (m - rank) * raw_p)
        running_max = max(running_max, adj_p)
        adjusted[idx] = running_max

    updated: list[dict[str, Any]] = []
    for i, r in enumerate(results):
        item = dict(r)
        if i in adjusted:
            item["holm_p_value"] = _safe_float(adjusted[i])
            item["exploratory"] = True
        updated.append(item)
    return updated


def execute_hypothesis_test(df: pd.DataFrame, hypothesis: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a structured hypothesis dict to its single primary statistical test."""
    test_type = hypothesis.get("test_type", "none")
    vars_dict = hypothesis.get("variables", {})

    if test_type == "two_group":
        res = run_two_group_test(df, vars_dict["group_col"], vars_dict["value_col"])
    elif test_type == "anova":
        res = run_anova_test(df, vars_dict["group_col"], vars_dict["value_col"])
    elif test_type == "correlation":
        res = run_correlation(df, vars_dict["col_x"], vars_dict["col_y"])
    elif test_type == "ols_regression":
        res = run_ols_regression(df, vars_dict["target_col"], vars_dict["feature_cols"])
    elif test_type == "chi_square":
        res = run_chi_square(df, vars_dict["col_a"], vars_dict["col_b"])
    else:
        res = {
            "test_type": test_type,
            "status": "skipped",
            "skip_reason": "No executable test specified.",
        }

    return {
        "hypothesis_id": hypothesis.get("id", "H?"),
        "statement": hypothesis.get("statement", ""),
        "exploratory": True,
        **res,
    }
