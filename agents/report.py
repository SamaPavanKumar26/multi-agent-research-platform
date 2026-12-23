"""Report agent: compiles all verified findings into report.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from llm import get_llm_provider
from state import ResearchState


def _fmt_num(value: Any, decimals: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def _fmt_p_clause(label: str, value: Any) -> str:
    if value is None:
        return f"{label} = N/A"
    val = float(value)
    if val < 0.0001:
        return f"{label} < 0.0001"
    return f"{label} = {val:.4f}"


def _build_direct_answer(results: list[dict[str, Any]]) -> str:
    """Build a direct, plain-language answer at the top of the report."""
    primary = next(
        (r for r in results if r.get("answers_question") and r.get("status") == "ok"),
        None,
    )
    if primary is None:
        primary = next((r for r in results if r.get("status") == "ok"), None)

    if primary is None:
        return (
            "No primary statistical test could be completed on the provided dataset "
            "(exploratory; see skipped/error details below)."
        )

    if primary.get("test_type") == "two_group":
        groups = primary.get("groups", {})
        higher = primary.get("higher_group", "")
        lower = primary.get("lower_group", "")
        val_col = primary.get("value_col", "outcome")
        m_high = _fmt_num(groups.get(higher, {}).get("mean"), 2)
        m_low = _fmt_num(groups.get(lower, {}).get("mean"), 2)
        ci_low = _fmt_num(primary.get("ci_95_low"), 2)
        ci_high = _fmt_num(primary.get("ci_95_high"), 2)
        diff = _fmt_num(primary.get("difference"), 2)
        direction = primary.get("effect_size_direction", "")
        d_val = _fmt_num(primary.get("effect_size"))
        holm_clause = _fmt_p_clause("Holm-adjusted p", primary.get("holm_p_value"))
        raw_sentence = (
            f"**Raw:** {higher} had higher mean {val_col} than {lower} ({m_high} vs {m_low}) "
            f"(difference ({direction}) = {diff}, 95% CI [{ci_low}, {ci_high}], "
            f"Cohen's d ({direction}) = {d_val}, {holm_clause}; **exploratory**)."
        )

        adj = primary.get("baseline_adjusted")
        if isinstance(adj, dict):
            adj_diff = _fmt_num(adj.get("adjusted_difference"), 2)
            adj_ci_lo = _fmt_num(adj.get("ci_95_low"), 2)
            adj_ci_hi = _fmt_num(adj.get("ci_95_high"), 2)
            adj_p_str = _fmt_p_clause("p", adj.get("p_value"))
            adj_holm_str = _fmt_p_clause("Holm-adjusted p", adj.get("holm_p_value"))
            cov_str = ", ".join(adj.get("covariates", []))
            raw_sig = isinstance(primary.get("p_value"), (int, float)) and primary["p_value"] < 0.05
            adj_sig = isinstance(adj.get("p_value"), (int, float)) and adj["p_value"] < 0.05

            adj_sentence = (
                f" **Baseline-adjusted ({cov_str}):** difference ({direction}) = {adj_diff}, "
                f"95% CI [{adj_ci_lo}, {adj_ci_hi}], {adj_p_str}, {adj_holm_str} (exploratory)."
            )
            if raw_sig and not adj_sig:
                adj_sentence += (
                    " **The raw group difference disappears after adjusting for baseline covariates**, "
                    "indicating the unadjusted difference was confounded by baseline imbalance."
                )
            return (
                raw_sentence
                + adj_sentence
                + " This indicates a causal effect only if units were randomly assigned to groups."
            )

        return (
            raw_sentence
            + " This indicates a causal effect only if units were randomly assigned to groups."
        )

    stat_name = primary.get("statistic_name", "stat")
    stat_val = _fmt_num(primary.get("statistic"))
    eff_name = primary.get("effect_size_name", "effect size")
    eff_val = _fmt_num(primary.get("effect_size"))
    holm_clause = _fmt_p_clause("Holm-adjusted p", primary.get("holm_p_value"))
    return (
        f"Primary exploratory result ({primary.get('hypothesis_id', 'H1')}): "
        f"{primary.get('statement', '')} "
        f"({stat_name} = {stat_val}, {eff_name} = {eff_val}, {holm_clause}; **exploratory**). "
        "Observational associations do not establish causation without random assignment."
    )


def _format_test_result(res: dict[str, Any]) -> list[str]:
    attempt = res.get("attempt", 0)
    role_label = (
        "Primary — Answers Research Question"
        if res.get("answers_question")
        else "Secondary"
    )
    lines = [
        f"### {res.get('hypothesis_id', 'H?')} ({role_label}, Attempt {attempt}, Exploratory): {res.get('statement', '')}"
    ]
    test_type = res.get("test_type", "unknown")
    primary_test = res.get("primary_test", test_type)
    status = res.get("status", "unknown")
    lines.append(
        f"- **Primary Test:** `{primary_test}` (`{test_type}`) | "
        f"**Status:** `{status}` | **Classification:** `exploratory`"
    )

    if status == "skipped":
        n_dropped = res.get("n_dropped")
        if n_dropped is not None:
            lines.append(f"- **Incomplete Rows Dropped:** {n_dropped}")
        lines.append(f"- **Skipped Reason:** {res.get('skip_reason', 'N/A')}")
        return lines
    if status != "ok":
        lines.append(f"- **Error:** {res.get('error') or res.get('reason') or 'N/A'}")
        return lines

    n_dropped = res.get("n_dropped", 0)
    lines.append(
        f"- **Sample Size (n):** {res.get('n_total', 'N/A')} (dropped {n_dropped} incomplete row(s))"
    )
    if res.get("small_sample_warning"):
        lines.append(f"- **Warning:** {res['small_sample_warning']}")
    if res.get("outlier_warning"):
        lines.append(f"- **Outlier Warning:** {res['outlier_warning']}")
    if res.get("baseline_imbalance_warning"):
        lines.append(f"- **Baseline Imbalance Warning:** {res['baseline_imbalance_warning']}")

    stat_name = res.get("statistic_name", "stat")
    raw_p_str = _fmt_p_clause("raw p", res.get("p_value"))
    holm_p_str = _fmt_p_clause("Holm-adjusted p", res.get("holm_p_value"))
    lines.append(
        f"- **Test Statistic & p-value:** {stat_name} = {_fmt_num(res.get('statistic'))}, "
        f"{raw_p_str}, {holm_p_str}"
    )

    eff_name = res.get("effect_size_name", "effect")
    eff_dir = res.get("effect_size_direction")
    eff_label = f"{eff_name}, {eff_dir}" if eff_dir else eff_name
    lines.append(
        f"- **Effect Size ({eff_label}):** {_fmt_num(res.get('effect_size'))}"
    )

    if test_type == "two_group":
        lines.append(
            f"- **95% CI for Mean Difference ({res.get('difference_direction', '')}):** "
            f"{_fmt_num(res.get('difference'), 2)} "
            f"[{_fmt_num(res.get('ci_95_low'), 2)}, {_fmt_num(res.get('ci_95_high'), 2)}]"
        )
        for gname, gstats in res.get("groups", {}).items():
            lines.append(
                f"  - Group `{gname}`: n = {gstats['n']}, "
                f"mean = {_fmt_num(gstats['mean'], 2)}, sd = {_fmt_num(gstats['std'], 2)}"
            )
        for imb in res.get("baseline_imbalance", []):
            flag = " (IMBALANCED > 0.25)" if imb.get("imbalanced") else ""
            lines.append(
                f"  - Baseline `{imb['column']}`: SMD ({res.get('difference_direction', '')}) = "
                f"{_fmt_num(imb.get('smd'), 3)}{flag}"
            )
        adj = res.get("baseline_adjusted")
        if isinstance(adj, dict):
            covs = ", ".join(adj.get("covariates", []))
            adj_p = _fmt_p_clause("p", adj.get("p_value"))
            adj_holm = _fmt_p_clause("Holm-adjusted p", adj.get("holm_p_value"))
            lines.append(
                f"- **Baseline-Adjusted OLS (`{res.get('value_col')} ~ {res.get('group_col')} + {covs}`):** "
                f"adjusted diff = {_fmt_num(adj.get('adjusted_difference'), 2)}, "
                f"95% CI [{_fmt_num(adj.get('ci_95_low'), 2)}, {_fmt_num(adj.get('ci_95_high'), 2)}], "
                f"{adj_p}, {adj_holm} (n = {adj.get('n_total')})"
            )
    elif test_type == "anova":
        for gname, gstats in res.get("group_summaries", {}).items():
            lines.append(
                f"  - Group `{gname}`: n = {gstats['n']}, "
                f"mean = {_fmt_num(gstats['mean'], 2)}, sd = {_fmt_num(gstats['std'], 2)}"
            )
    elif test_type == "ols_regression":
        lines.append(f"- **Adjusted R^2:** {_fmt_num(res.get('adj_r_squared'))}")
        for coef_name, coef_vals in res.get("coefficients", {}).items():
            p_str = _fmt_p_clause("p", coef_vals["p_value"])
            lines.append(
                f"  - `{coef_name}`: beta = {_fmt_num(coef_vals['estimate'])}, "
                f"SE = {_fmt_num(coef_vals['std_err'])}, {p_str}"
            )
    elif test_type == "chi_square":
        lines.append(f"- **Degrees of Freedom:** {res.get('dof')}")

    return lines


def report_node(state: ResearchState) -> dict[str, Any]:
    """Render the final Markdown report and write it to output_path."""
    provider = get_llm_provider(state.get("provider_name", "auto"))
    summary_resp = provider.generate(
        role="report",
        prompt="Summarize verified findings.",
        context={"experiment_results": state.get("experiment_results", [])},
    )
    meta = summary_resp.pop("_llm_meta", {"provider": "mock", "model": "mock", "fallback_reason": None})
    usage = dict(state.get("llm_usage", {}))
    usage["report"] = meta

    log = list(state.get("execution_log", []))
    log.append("report")

    profile = state.get("data_profile", {})
    lit = state.get("literature_summary", {})
    lead = state.get("lead_plan", {})
    results = state.get("experiment_results", [])
    retries_used = min(int(state.get("retry_count", 0)), int(state.get("max_retries", 2)))

    direct_answer = _build_direct_answer(results)
    small_warnings = [r["small_sample_warning"] for r in results if r.get("small_sample_warning")]

    primary_results = [r for r in results if r.get("answers_question")]
    secondary_results = [r for r in results if not r.get("answers_question")]

    lines: list[str] = [
        "# Multi-Agent Research Report",
        "",
        f"**Research Question:** {state['question']}",
        f"**Dataset:** `{state['data_path']}`",
        f"**Critic Approved:** {state.get('critic_approved', False)} "
        f"(Retries used: {retries_used}/{state.get('max_retries', 2)})",
        "",
        "## Direct Answer",
        direct_answer,
        "",
    ]

    if small_warnings or int(profile.get("n_rows", 0)) < 20:
        warn_msg = (
            small_warnings[0]
            if small_warnings
            else f"Small-sample warning: dataset has {profile.get('n_rows', 0)} rows (< 20); interpret with caution."
        )
        lines.extend([f"> **[SMALL-SAMPLE WARNING]** {warn_msg}", ""])

    lines.extend(
        [
            "## Executive Summary",
            summary_resp.get("executive_summary", ""),
            "",
            "## 1. Research Plan (Research Lead)",
            f"- **Objective:** {lead.get('objective', '')}",
            "",
            "## 2. Literature Review (arXiv API)",
            f"- **Search Query:** `{lit.get('query', 'N/A')}` (cached: {lit.get('cached', False)})",
            f"- **Status:** `{lit.get('status', 'unavailable')}` — {lit.get('summary', '')}",
            f"- **Papers Retrieved:** {len(lit.get('papers', []))}",
        ]
    )

    papers = lit.get("papers", [])
    if papers:
        lines.extend(
            [
                "",
                "> **Disclaimer:** Papers below were retrieved automatically from arXiv and are labelled **possibly related** (relevance not verified). They are **not** claimed to support the statistical findings.",
            ]
        )
        for idx, paper in enumerate(papers, start=1):
            authors_str = ", ".join(paper.get("authors", [])) or "Unknown"
            lines.extend(
                [
                    "",
                    f"### {idx}. [{paper.get('label', 'possibly related')}] {paper.get('title', 'Untitled')}",
                    f"- **Authors:** {authors_str}",
                    f"- **Year:** {paper.get('year', 'N/A')} | **URL:** {paper.get('url', 'N/A')}",
                    f"- **Abstract:** {paper.get('abstract', '')}",
                ]
            )

    lines.extend(
        [
            "",
            "## 3. Dataset Profile (Data Agent)",
            f"- **Rows:** {profile.get('n_rows', 'N/A')} | **Columns:** {profile.get('n_columns', 'N/A')}",
            f"- **Numeric Columns:** {', '.join(profile.get('numeric_columns', [])) or 'None'}",
            f"- **Categorical Columns:** {', '.join(profile.get('categorical_columns', [])) or 'None'}",
            f"- **ID Columns Excluded from Analysis:** {', '.join(profile.get('id_columns', [])) or 'None'}",
            "",
            "## 4. Exploratory Statistical Experiment Results (pandas / SciPy / statsmodels)",
            "> **Note:** All findings below are **exploratory** and include **Holm-Bonferroni** adjusted p-values across all tests executed across all attempts.",
            "",
            "### Primary Hypothesis (Answers Research Question)",
        ]
    )

    for res in primary_results:
        lines.append("")
        lines.extend(_format_test_result(res))

    if secondary_results:
        lines.extend(["", "### Secondary Hypotheses (Exploratory)"])
        for res in secondary_results:
            lines.append("")
            lines.extend(_format_test_result(res))

    lines.extend(
        [
            "",
            "## 5. Critic Review",
            f"- **Approved:** {state.get('critic_approved', False)}",
            f"- **Feedback:** {state.get('critic_feedback', '')}",
            "",
            "## 6. Execution Trace",
            f"`{' -> '.join(log)}`",
            "",
            "## 7. LLM Provider Usage",
        ]
    )

    for agent_name in ("research_lead", "hypothesis", "critic", "report"):
        info = usage.get(agent_name)
        if not info:
            continue
        prov = info.get("provider", "mock")
        model = info.get("model", "mock")
        fb = info.get("fallback_reason")
        line = f"- **{agent_name}:** `{prov}` (`{model}`)"
        if fb:
            line += f" — {fb}"
        lines.append(line)

    lines.append("")

    markdown = "\n".join(lines)
    raw_out = state.get("output_path")
    if raw_out:
        output_path = Path(raw_out)
        output_path.write_text(markdown, encoding="utf-8")

    return {
        "report_markdown": markdown,
        "execution_log": log,
        "llm_usage": usage,
    }
