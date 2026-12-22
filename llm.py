"""Unified LLM provider interface with an offline mock implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """Abstract base class for all LLM providers."""

    @abstractmethod
    def generate(
        self,
        role: str,
        prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate a structured response for an agent role."""


class MockLLMProvider(LLMProvider):
    """Deterministic offline LLM provider requiring no API keys."""

    def generate(
        self,
        role: str,
        prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ctx = context or {}
        handlers = {
            "research_lead": self._lead_response,
            "hypothesis": self._hypothesis_response,
            "critic": self._critic_response,
            "report": self._report_response,
        }
        handler = handlers.get(role)
        if handler is None:
            return {"role": role, "text": f"[MockLLM] Acknowledged prompt for {role}."}
        return handler(prompt, ctx)

    def _lead_response(self, prompt: str, ctx: dict[str, Any]) -> dict[str, Any]:
        question = ctx.get("question", prompt)
        return {
            "objective": f"Investigate: {question}",
            "steps": [
                "Check literature placeholder (no external search in Step 1).",
                "Profile dataset schema, missingness, and summary distributions.",
                "Formulate testable quantitative hypotheses grounded in data_profile.",
                "Execute one primary statistical test per hypothesis via pandas/SciPy/statsmodels.",
                "Critique methodology (never rejecting on p >= 0.05) with max 2 retries.",
                "Apply Holm correction across all tests and compile exploratory report.md.",
            ],
            "notes": "Offline mock planning mode active.",
        }

    def _hypothesis_response(self, prompt: str, ctx: dict[str, Any]) -> dict[str, Any]:
        """Generate hypotheses strictly from data_profile with zero hardcoded column names."""
        profile = ctx.get("data_profile", {})
        valid_columns = set(profile.get("columns", []))
        numeric_cols: list[str] = [
            c for c in profile.get("numeric_columns", [])
            if c in valid_columns
            and not profile.get("numeric_summary", {}).get(c, {}).get("is_constant", False)
        ]
        categorical_cols: list[str] = [
            c for c in profile.get("categorical_columns", [])
            if c in valid_columns
        ]
        cat_summary: dict[str, Any] = profile.get("categorical_summary", {})
        n_rows: int = int(profile.get("n_rows", 0))
        retry_count: int = int(ctx.get("retry_count", 0))
        feedback: str = ctx.get("critic_feedback", "")

        usable_cats = [
            c for c in categorical_cols
            if 2 <= cat_summary.get(c, {}).get("unique_count", 0) <= 10
            and cat_summary.get(c, {}).get("unique_count", 0) < max(n_rows, 2)
        ]
        binary_cats = [
            c for c in usable_cats
            if cat_summary.get(c, {}).get("unique_count", 0) == 2
        ]
        multi_cats = [
            c for c in usable_cats
            if cat_summary.get(c, {}).get("unique_count", 0) > 2
        ]

        outcome_col = numeric_cols[-1] if numeric_cols else None
        predictor_numerics = [c for c in numeric_cols if c != outcome_col]

        hypotheses: list[dict[str, Any]] = []

        if binary_cats and outcome_col:
            grp = binary_cats[0]
            hypotheses.append(
                {
                    "id": f"H{len(hypotheses) + 1}",
                    "role": "primary",
                    "answers_question": True,
                    "statement": f"Mean {outcome_col} differs between {grp} groups.",
                    "test_type": "two_group",
                    "variables": {"group_col": grp, "value_col": outcome_col},
                    "rationale": f"Primary Welch's t-test comparing {outcome_col} across {grp}.",
                }
            )

        if predictor_numerics and outcome_col:
            pred = predictor_numerics[-1]
            is_primary = len(hypotheses) == 0
            hypotheses.append(
                {
                    "id": f"H{len(hypotheses) + 1}",
                    "role": "primary" if is_primary else "secondary",
                    "answers_question": is_primary,
                    "statement": f"{pred} is linearly correlated with {outcome_col}.",
                    "test_type": "correlation",
                    "variables": {"col_x": pred, "col_y": outcome_col},
                    "rationale": f"Primary Pearson correlation between {pred} and {outcome_col}.",
                }
            )

        if len(predictor_numerics) >= 1 and outcome_col:
            features = predictor_numerics[:3]
            is_primary = len(hypotheses) == 0
            hypotheses.append(
                {
                    "id": f"H{len(hypotheses) + 1}",
                    "role": "primary" if is_primary else "secondary",
                    "answers_question": is_primary,
                    "statement": f"Linear combination of {', '.join(features)} explains variance in {outcome_col}.",
                    "test_type": "ols_regression",
                    "variables": {"target_col": outcome_col, "feature_cols": features},
                    "rationale": "Primary OLS regression F-test.",
                }
            )

        if retry_count > 0:
            if multi_cats and outcome_col:
                hypotheses.append(
                    {
                        "id": f"H{len(hypotheses) + 1}",
                        "role": "secondary",
                        "answers_question": False,
                        "statement": f"{outcome_col} differs across {multi_cats[0]} categories.",
                        "test_type": "anova",
                        "variables": {"group_col": multi_cats[0], "value_col": outcome_col},
                        "rationale": f"Added on revision {retry_count}: {feedback}",
                    }
                )
            elif len(usable_cats) >= 2:
                hypotheses.append(
                    {
                        "id": f"H{len(hypotheses) + 1}",
                        "role": "secondary",
                        "answers_question": False,
                        "statement": f"{usable_cats[0]} and {usable_cats[1]} are associated.",
                        "test_type": "chi_square",
                        "variables": {"col_a": usable_cats[0], "col_b": usable_cats[1]},
                        "rationale": f"Added on revision {retry_count}: {feedback}",
                    }
                )

        if not hypotheses:
            hypotheses.append(
                {
                    "id": "H1",
                    "role": "primary",
                    "answers_question": True,
                    "statement": "Dataset lacks suitable non-constant numeric/categorical pairs for automated testing.",
                    "test_type": "none",
                    "variables": {},
                    "rationale": "Fallback when no testable column pairs are detected in data_profile.",
                }
            )

        return {"hypotheses": hypotheses, "revision": retry_count}

    def _critic_response(self, prompt: str, ctx: dict[str, Any]) -> dict[str, Any]:
        """Critique methodology only; NEVER reject because p >= 0.05."""
        results: list[dict[str, Any]] = ctx.get("experiment_results", [])
        if not results:
            return {
                "approved": False,
                "feedback": "Methodological issue: no statistical test results were produced.",
            }

        errors = [r for r in results if r.get("status") == "error"]
        if errors:
            reasons = "; ".join(str(e.get("error", "unknown error")) for e in errors)
            return {
                "approved": False,
                "feedback": f"Methodological issue: {len(errors)} test(s) had execution/column errors ({reasons}).",
            }

        missing_effect = [
            r for r in results
            if r.get("status") == "ok" and r.get("effect_size") is None
        ]
        if missing_effect:
            return {
                "approved": False,
                "feedback": "Methodological issue: completed test(s) missing effect size.",
            }

        # Non-significant p-values (p >= 0.05) and cleanly skipped tests are valid outcomes, not method errors.
        return {
            "approved": True,
            "feedback": (
                f"Methodology verified across {len(results)} recorded test(s). "
                "All column references, primary test selections, and effect sizes are valid."
            ),
        }

    def _report_response(self, prompt: str, ctx: dict[str, Any]) -> dict[str, Any]:
        results: list[dict[str, Any]] = ctx.get("experiment_results", [])
        ok_results = [r for r in results if r.get("status") == "ok"]
        sig_holm = [
            r for r in ok_results
            if isinstance(r.get("holm_p_value"), (int, float)) and r["holm_p_value"] < 0.05
        ]
        return {
            "executive_summary": (
                f"Completed {len(ok_results)} valid exploratory test(s) out of {len(results)} total "
                f"recorded test(s); {len(sig_holm)} remained significant after Holm-Bonferroni correction (alpha = 0.05)."
            )
        }


def get_llm_provider(name: str = "mock") -> LLMProvider:
    """Factory returning an LLMProvider instance by name."""
    normalized = (name or "mock").strip().lower()
    if normalized == "mock":
        return MockLLMProvider()
    raise ValueError(f"Unsupported LLM provider '{name}'. Only 'mock' is available in Step 1.")
