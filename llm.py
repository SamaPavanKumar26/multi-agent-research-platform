"""Unified LLM provider interface with Groq and offline Mock implementations."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_TIMEOUT_SEC = 15.0
MAX_LOW_CARDINALITY_VALUES = 10

ALLOWED_TEST_TYPES = frozenset(
    {"two_group", "anova", "correlation", "ols_regression", "chi_square", "none"}
)

REQUIRED_TEST_VARS: dict[str, set[str]] = {
    "two_group": {"group_col", "value_col"},
    "anova": {"group_col", "value_col"},
    "correlation": {"col_x", "col_y"},
    "ols_regression": {"target_col", "feature_cols"},
    "chi_square": {"col_a", "col_b"},
    "none": set(),
}


def _load_dotenv_if_enabled() -> None:
    """Load .env unless DISABLE_DOTENV=1 (used by tests), without overriding env."""
    if os.environ.get("DISABLE_DOTENV") == "1":
        return
    env_path = Path(".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def sanitize_profile_for_llm(profile: dict[str, Any]) -> dict[str, Any]:
    """Strip high-cardinality/free-text values; never send raw CSV rows."""
    cat_summary = profile.get("categorical_summary", {})
    safe_cat: dict[str, dict[str, Any]] = {}
    for col, info in cat_summary.items():
        unique_count = int(info.get("unique_count", 0))
        entry: dict[str, Any] = {
            "count": info.get("count", 0),
            "missing": info.get("missing", 0),
            "unique_count": unique_count,
        }
        # Only include category labels for low-cardinality columns
        if 0 < unique_count <= MAX_LOW_CARDINALITY_VALUES:
            entry["categories"] = list((info.get("top_values") or {}).keys())
        safe_cat[col] = entry

    return {
        "n_rows": profile.get("n_rows", 0),
        "n_columns": profile.get("n_columns", 0),
        "numeric_columns": list(profile.get("numeric_columns", [])),
        "categorical_columns": list(profile.get("categorical_columns", [])),
        "id_columns": list(profile.get("id_columns", [])),
        "numeric_summary": profile.get("numeric_summary", {}),
        "categorical_summary": safe_cat,
    }


def _collect_verified_numbers(ctx: dict[str, Any]) -> set[str]:
    """Collect stringified numbers from computed results so unverified LLM numbers are rejected."""
    allowed = {"0.05", "0", "1", "2"}
    results = ctx.get("experiment_results", [])
    allowed.add(str(len(results)))
    ok_count = sum(1 for r in results if r.get("status") == "ok")
    allowed.add(str(ok_count))
    sig_holm = sum(
        1
        for r in results
        if r.get("status") == "ok"
        and isinstance(r.get("holm_p_value"), (int, float))
        and r["holm_p_value"] < 0.05
    )
    allowed.add(str(sig_holm))

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            allowed.add(str(obj))
        elif isinstance(obj, float):
            allowed.add(f"{obj:.4f}")
            allowed.add(f"{obj:.2f}")
            allowed.add(str(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(results)
    return allowed


def _has_unverified_numbers(text: str, ctx: dict[str, Any]) -> bool:
    """Return True if text contains numeric tokens not present in verified results."""
    verified = _collect_verified_numbers(ctx)
    tokens = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    return any(tok not in verified for tok in tokens)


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
        out = (
            handler(prompt, ctx)
            if handler is not None
            else {"role": role, "text": f"[MockLLM] Acknowledged prompt for {role}."}
        )
        out["_llm_meta"] = {"provider": "mock", "model": "mock", "fallback_reason": None}
        return out

    def _lead_response(self, prompt: str, ctx: dict[str, Any]) -> dict[str, Any]:
        question = ctx.get("question", prompt)
        return {
            "objective": f"Investigate: {question}",
            "steps": [
                "Check literature via arXiv API (or continue gracefully if offline).",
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
            c
            for c in profile.get("numeric_columns", [])
            if c in valid_columns
            and not profile.get("numeric_summary", {}).get(c, {}).get("is_constant", False)
        ]
        categorical_cols: list[str] = [
            c for c in profile.get("categorical_columns", []) if c in valid_columns
        ]
        cat_summary: dict[str, Any] = profile.get("categorical_summary", {})
        n_rows: int = int(profile.get("n_rows", 0))
        retry_count: int = int(ctx.get("retry_count", 0))
        feedback: str = ctx.get("critic_feedback", "")

        usable_cats = [
            c
            for c in categorical_cols
            if 2 <= cat_summary.get(c, {}).get("unique_count", 0) <= 10
            and cat_summary.get(c, {}).get("unique_count", 0) < max(n_rows, 2)
        ]
        binary_cats = [
            c for c in usable_cats if cat_summary.get(c, {}).get("unique_count", 0) == 2
        ]
        multi_cats = [
            c for c in usable_cats if cat_summary.get(c, {}).get("unique_count", 0) > 2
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
            r
            for r in results
            if r.get("status") == "ok" and r.get("effect_size") is None
        ]
        if missing_effect:
            return {
                "approved": False,
                "feedback": "Methodological issue: completed test(s) missing effect size.",
            }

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
            r
            for r in ok_results
            if isinstance(r.get("holm_p_value"), (int, float)) and r["holm_p_value"] < 0.05
        ]
        return {
            "executive_summary": (
                f"Completed {len(ok_results)} valid exploratory test(s) out of {len(results)} total "
                f"recorded test(s); {len(sig_holm)} remained significant after Holm-Bonferroni correction (alpha = 0.05)."
            )
        }


class GroqLLMProvider(LLMProvider):
    """Groq OpenAI-compatible provider with strict validation and per-agent mock fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = DEFAULT_GROQ_TIMEOUT_SEC,
    ) -> None:
        self._api_key = (
            api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        ).strip()
        self.model = (
            model if model is not None else os.environ.get("GROQ_MODEL", "")
        ).strip() or DEFAULT_GROQ_MODEL
        self.timeout = timeout
        self._mock = MockLLMProvider()

    def _fallback(
        self,
        role: str,
        prompt: str,
        ctx: dict[str, Any],
        reason: str,
    ) -> dict[str, Any]:
        out = self._mock.generate(role, prompt, ctx)
        out["_llm_meta"] = {
            "provider": "mock",
            "model": "mock",
            "fallback_reason": f"Fallback from groq ({self.model}): {reason}",
        }
        return out

    def _build_messages(
        self,
        role: str,
        prompt: str,
        ctx: dict[str, Any],
    ) -> list[dict[str, str]]:
        if role == "research_lead":
            user_payload = {"question": ctx.get("question", prompt)}
            schema_hint = '{"objective": "string", "steps": ["string", ...]}'
        elif role == "hypothesis":
            profile = ctx.get("data_profile", {})
            safe_profile = sanitize_profile_for_llm(profile)
            allowed_cols = [
                c for c in (safe_profile["numeric_columns"] + safe_profile["categorical_columns"])
                if c not in set(safe_profile["id_columns"])
            ]
            user_payload = {
                "question": ctx.get("question", prompt),
                "allowed_columns": allowed_cols,
                "data_profile": safe_profile,
                "retry_count": ctx.get("retry_count", 0),
                "critic_feedback": ctx.get("critic_feedback", ""),
            }
            schema_hint = (
                '{"hypotheses": [{"id": "H1", "role": "primary"|"secondary", '
                '"answers_question": true|false, "statement": "string", '
                '"test_type": "two_group"|"anova"|"correlation"|"ols_regression"|"chi_square", '
                '"variables": {...}, "rationale": "string"}]}. '
                "Required variables keys by test_type: "
                'two_group -> {"group_col": col, "value_col": col}; '
                'anova -> {"group_col": col, "value_col": col}; '
                'correlation -> {"col_x": col, "col_y": col}; '
                'ols_regression -> {"target_col": col, "feature_cols": [col, ...]}; '
                'chi_square -> {"col_a": col, "col_b": col}. '
                f"Use ONLY column names from allowed_columns: {allowed_cols}."
            )
        elif role == "critic":
            user_payload = {
                "question": ctx.get("question", prompt),
                "hypotheses": ctx.get("hypotheses", []),
                "n_results": len(ctx.get("experiment_results", [])),
            }
            schema_hint = '{"feedback": "string"}'
        elif role == "report":
            user_payload = {
                "n_results": len(ctx.get("experiment_results", [])),
                "n_ok": sum(1 for r in ctx.get("experiment_results", []) if r.get("status") == "ok"),
            }
            schema_hint = '{"executive_summary": "string (do not invent any numbers)"}'
        else:
            user_payload = {"prompt": prompt}
            schema_hint = '{"text": "string"}'

        system_msg = (
            f"You are the {role} agent in a statistical research platform. "
            f"Respond ONLY with valid JSON matching: {schema_hint}. "
            "Use only column names present in data_profile (never id_columns). "
            "Never compute or invent statistics."
        )
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": json.dumps(user_payload)},
        ]

    def _validate_response(
        self,
        role: str,
        parsed: Any,
        ctx: dict[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(parsed, dict):
            raise ValueError("LLM response must be a JSON object.")

        if role == "research_lead":
            if not isinstance(parsed.get("objective"), str) or not parsed["objective"].strip():
                raise ValueError("Missing objective in research_lead response.")
            steps = parsed.get("steps")
            if not isinstance(steps, list) or not all(isinstance(s, str) for s in steps):
                raise ValueError("Invalid steps in research_lead response.")
            return {"objective": parsed["objective"].strip(), "steps": steps}

        if role == "hypothesis":
            hyps = parsed.get("hypotheses")
            if not isinstance(hyps, list) or not hyps:
                raise ValueError("Missing hypotheses list.")
            profile = ctx.get("data_profile", {})
            valid_cols = set(profile.get("columns", [])) - set(profile.get("id_columns", []))
            validated: list[dict[str, Any]] = []
            for idx, hyp in enumerate(hyps, start=1):
                if not isinstance(hyp, dict):
                    raise ValueError("Hypothesis entry must be an object.")
                test_type = hyp.get("test_type")
                if test_type not in ALLOWED_TEST_TYPES:
                    raise ValueError(f"Invalid test_type: {test_type}")
                vars_dict = hyp.get("variables", {})
                if not isinstance(vars_dict, dict):
                    raise ValueError("Hypothesis variables must be an object.")
                req_keys = REQUIRED_TEST_VARS[test_type]
                if not req_keys.issubset(vars_dict.keys()):
                    missing_keys = sorted(req_keys - set(vars_dict.keys()))
                    raise ValueError(
                        f"Missing variable keys for {test_type}: {', '.join(missing_keys)}."
                    )
                for v in vars_dict.values():
                    cols_to_check = v if isinstance(v, list) else [v]
                    bad_cols = [str(c) for c in cols_to_check if str(c) not in valid_cols]
                    if not cols_to_check or bad_cols:
                        raise ValueError(
                            f"Hypothesis references unknown or ID column(s): {', '.join(bad_cols) or 'empty'}."
                        )
                validated.append(
                    {
                        "id": str(hyp.get("id") or f"H{idx}"),
                        "role": "primary" if idx == 1 else "secondary",
                        "answers_question": bool(hyp.get("answers_question", idx == 1)),
                        "statement": str(hyp.get("statement") or ""),
                        "test_type": test_type,
                        "variables": vars_dict,
                        "rationale": str(hyp.get("rationale") or ""),
                    }
                )
            return {"hypotheses": validated, "revision": int(ctx.get("retry_count", 0))}

        if role == "critic":
            fb = parsed.get("feedback")
            if not isinstance(fb, str) or not fb.strip():
                raise ValueError("Missing feedback in critic response.")
            return {"feedback": fb.strip()}

        if role == "report":
            summary = parsed.get("executive_summary")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("Missing executive_summary in report response.")
            if _has_unverified_numbers(summary, ctx):
                raise ValueError("Report summary contained unverified numbers.")
            return {"executive_summary": summary.strip()}

        return parsed

    def _call_groq(self, messages: list[dict[str, str]]) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            GROQ_API_URL,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "User-Agent": "MultiAgentResearchPlatform/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
        envelope = json.loads(raw_body)
        return str(envelope["choices"][0]["message"]["content"])

    def generate(
        self,
        role: str,
        prompt: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ctx = context or {}
        if not self._api_key:
            return self._fallback(role, prompt, ctx, "missing GROQ_API_KEY")

        messages = self._build_messages(role, prompt, ctx)

        for attempt in range(2):
            content = ""
            try:
                content = self._call_groq(messages)
                parsed = json.loads(content)
                validated = self._validate_response(role, parsed, ctx)
                validated["_llm_meta"] = {
                    "provider": "groq",
                    "model": self.model,
                    "fallback_reason": None,
                }
                return validated
            except TimeoutError as exc:
                return self._fallback(role, prompt, ctx, f"timeout ({type(exc).__name__})")
            except (urllib.error.HTTPError, urllib.error.URLError, OSError) as exc:
                return self._fallback(role, prompt, ctx, f"network/API error ({type(exc).__name__})")
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError) as exc:
                if isinstance(exc, json.JSONDecodeError):
                    err_detail = f"invalid JSON ({exc.msg})"
                elif isinstance(exc, ValueError):
                    err_detail = str(exc)
                else:
                    err_detail = f"malformed response ({type(exc).__name__})"
                if attempt == 0:
                    messages = messages + [
                        {"role": "assistant", "content": content or "{}"},
                        {
                            "role": "user",
                            "content": (
                                f"Validation failed: {err_detail}. "
                                "Return ONLY corrected valid JSON matching the exact schema."
                            ),
                        },
                    ]
                    continue
                return self._fallback(role, prompt, ctx, f"validation failed: {err_detail}")

        return self._fallback(role, prompt, ctx, "validation failed")


def get_llm_provider(name: str | None = None) -> LLMProvider:
    """Factory returning GroqLLMProvider when key exists (for 'auto') or MockLLMProvider."""
    _load_dotenv_if_enabled()
    normalized = (name or "auto").strip().lower()
    if normalized == "auto":
        if os.environ.get("GROQ_API_KEY", "").strip():
            return GroqLLMProvider()
        return MockLLMProvider()
    if normalized == "groq":
        return GroqLLMProvider()
    if normalized == "mock":
        return MockLLMProvider()
    raise ValueError(f"Unsupported LLM provider '{name}'. Expected 'auto', 'groq', or 'mock'.")
