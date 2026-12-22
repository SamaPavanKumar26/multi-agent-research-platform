"""Offline tests for GroqLLMProvider, validation, privacy, and per-agent fallback."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from agents.critic import critic_node
from graph import run_research_pipeline
from llm import (
    DEFAULT_GROQ_MODEL,
    GroqLLMProvider,
    MockLLMProvider,
    get_llm_provider,
    sanitize_profile_for_llm,
)
from state import ResearchState


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_auto_provider_selection_and_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(get_llm_provider("auto"), MockLLMProvider)

    monkeypatch.setenv("GROQ_API_KEY", "dummy-key-never-used-live")
    prov = get_llm_provider("auto")
    assert isinstance(prov, GroqLLMProvider)
    assert prov.model == DEFAULT_GROQ_MODEL

    monkeypatch.setenv("GROQ_MODEL", "custom/model-name")
    prov2 = get_llm_provider("auto")
    assert isinstance(prov2, GroqLLMProvider)
    assert prov2.model == "custom/model-name"


def test_sanitize_profile_omits_high_cardinality_and_raw_rows() -> None:
    profile = {
        "n_rows": 50,
        "n_columns": 3,
        "numeric_columns": ["rev"],
        "categorical_columns": ["variant", "free_text_notes"],
        "id_columns": ["session_id"],
        "numeric_summary": {"rev": {"mean": 10.0}},
        "categorical_summary": {
            "variant": {"count": 50, "missing": 0, "unique_count": 2, "top_values": {"A": 25, "B": 25}},
            "free_text_notes": {
                "count": 50,
                "missing": 0,
                "unique_count": 45,
                "top_values": {"sensitive user comment": 2},
            },
        },
    }
    safe = sanitize_profile_for_llm(profile)
    assert safe["categorical_summary"]["variant"]["categories"] == ["A", "B"]
    assert "categories" not in safe["categorical_summary"]["free_text_notes"]
    assert "top_values" not in safe["categorical_summary"]["free_text_notes"]
    assert "sensitive user comment" not in json.dumps(safe)


def test_groq_request_sends_user_agent_and_falls_back_on_errors_without_leaking_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_key = "gsk_dummy_secret_key_12345"
    seen_headers: list[dict] = []

    def ok_urlopen(req: urllib.request.Request, timeout: float = 0):
        seen_headers.append(dict(req.header_items()))
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "objective": "Test objective",
                                    "steps": ["Step 1"],
                                }
                            )
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", ok_urlopen)
    prov = GroqLLMProvider(api_key=dummy_key)
    res = prov.generate("research_lead", "Test?", {"question": "Test?"})
    assert res["objective"] == "Test objective"
    assert res["_llm_meta"]["provider"] == "groq"
    assert any(k.lower() == "user-agent" for k in seen_headers[0])

    # Timeout -> fallback to mock, never expose key
    def timeout_urlopen(req, timeout=0):
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", timeout_urlopen)
    res_to = prov.generate("research_lead", "Test?", {"question": "Test?"})
    assert res_to["_llm_meta"]["provider"] == "mock"
    assert "timeout" in res_to["_llm_meta"]["fallback_reason"].lower()
    assert dummy_key not in json.dumps(res_to)

    # Bad JSON -> fallback
    def bad_json_urlopen(req, timeout=0):
        return _FakeHTTPResponse({"choices": [{"message": {"content": "not-json{{"}}]})

    monkeypatch.setattr(urllib.request, "urlopen", bad_json_urlopen)
    res_bad = prov.generate("research_lead", "Test?", {"question": "Test?"})
    assert res_bad["_llm_meta"]["provider"] == "mock"
    assert "invalid json" in res_bad["_llm_meta"]["fallback_reason"].lower()

    # HTTP error -> fallback
    def http_err_urlopen(req, timeout=0):
        raise urllib.error.HTTPError(
            url="https://api.groq.com/openai/v1/chat/completions",
            code=500,
            msg="Server Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b""),
        )

    monkeypatch.setattr(urllib.request, "urlopen", http_err_urlopen)
    res_http = prov.generate("research_lead", "Test?", {"question": "Test?"})
    assert res_http["_llm_meta"]["provider"] == "mock"


def test_groq_rejects_unverified_numbers_in_report_and_invalid_columns_in_hypothesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def hallucinated_urlopen(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "report agent" in sys_msg:
            content = json.dumps({"executive_summary": "Revenue jumped by 99.99 percent across 1234 users."})
        else:
            content = json.dumps(
                {
                    "hypotheses": [
                        {
                            "id": "H1",
                            "statement": "Bad col",
                            "test_type": "two_group",
                            "variables": {"group_col": "nonexistent_col", "value_col": "rev"},
                        }
                    ]
                }
            )
        return _FakeHTTPResponse({"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr(urllib.request, "urlopen", hallucinated_urlopen)
    prov = GroqLLMProvider(api_key="dummy-key")

    hyp_out = prov.generate(
        "hypothesis",
        "Q",
        {
            "question": "Q",
            "data_profile": {
                "n_rows": 10,
                "columns": ["arm", "rev"],
                "numeric_columns": ["rev"],
                "categorical_columns": ["arm"],
                "id_columns": [],
                "numeric_summary": {"rev": {"is_constant": False}},
                "categorical_summary": {"arm": {"unique_count": 2}},
            },
        },
    )
    assert hyp_out["_llm_meta"]["provider"] == "mock"
    assert "nonexistent_col" in hyp_out["_llm_meta"]["fallback_reason"]

    rep_out = prov.generate(
        "report",
        "Summarize",
        {"experiment_results": [{"status": "ok", "p_value": 0.02, "holm_p_value": 0.02}]},
    )
    assert rep_out["_llm_meta"]["provider"] == "mock"
    assert "unverified numbers" in rep_out["_llm_meta"]["fallback_reason"].lower()
    assert "99.99" not in rep_out["executive_summary"]


def test_groq_validation_retries_once_with_error_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[dict]] = []

    def retry_urlopen(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        calls.append(body["messages"])
        if len(calls) == 1:
            # First attempt uses wrong variable key "group" instead of "group_col"
            content = json.dumps(
                {
                    "hypotheses": [
                        {
                            "id": "H1",
                            "statement": "Test",
                            "test_type": "two_group",
                            "variables": {"group": "arm", "value_col": "rev"},
                        }
                    ]
                }
            )
        else:
            # Second attempt corrects it after seeing the validation error
            content = json.dumps(
                {
                    "hypotheses": [
                        {
                            "id": "H1",
                            "statement": "Test",
                            "test_type": "two_group",
                            "variables": {"group_col": "arm", "value_col": "rev"},
                        }
                    ]
                }
            )
        return _FakeHTTPResponse({"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr(urllib.request, "urlopen", retry_urlopen)
    prov = GroqLLMProvider(api_key="dummy-key")
    out = prov.generate(
        "hypothesis",
        "Q",
        {
            "question": "Q",
            "data_profile": {
                "n_rows": 10,
                "columns": ["arm", "rev"],
                "numeric_columns": ["rev"],
                "categorical_columns": ["arm"],
                "id_columns": [],
                "numeric_summary": {"rev": {"is_constant": False}},
                "categorical_summary": {"arm": {"unique_count": 2}},
            },
        },
    )
    assert len(calls) == 2
    assert "Missing variable keys for two_group: group_col" in calls[1][-1]["content"]
    assert out["_llm_meta"]["provider"] == "groq"
    assert out["hypotheses"][0]["variables"]["group_col"] == "arm"


def test_critic_python_checks_stay_authoritative_over_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=0: _FakeHTTPResponse(
            {"choices": [{"message": {"content": json.dumps({"feedback": "Groq note"})}}]}
        ),
    )

    # Non-significant p >= 0.05 -> Python approves
    state_ok: ResearchState = {
        "question": "Q",
        "provider_name": "auto",
        "retry_count": 0,
        "hypotheses": [],
        "experiment_results": [{"status": "ok", "p_value": 0.81, "effect_size": 0.03}],
        "execution_log": [],
        "llm_usage": {},
    }
    out_ok = critic_node(state_ok)
    assert out_ok["critic_approved"] is True
    assert out_ok["llm_usage"]["critic"]["provider"] == "groq"

    # Method error -> Python rejects regardless of Groq
    state_err: ResearchState = {
        "question": "Q",
        "provider_name": "auto",
        "retry_count": 0,
        "hypotheses": [],
        "experiment_results": [{"status": "error", "error": "Column not found"}],
        "execution_log": [],
        "llm_usage": {},
    }
    out_err = critic_node(state_err)
    assert out_err["critic_approved"] is False


def test_per_agent_fallback_reported_in_report_md(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    monkeypatch.setattr(
        "agents.literature.search_arxiv",
        lambda q, **kw: {
            "status": "empty",
            "query": "(ti:test OR abs:test)",
            "cached": False,
            "papers": [],
            "note": "Mocked empty.",
        },
    )

    def mixed_urlopen(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "research_lead agent" in sys_msg:
            return _FakeHTTPResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"objective": "Groq-framed objective", "steps": ["Step 1"]}
                                )
                            }
                        }
                    ]
                }
            )
        raise TimeoutError("simulated timeout for other agents")

    monkeypatch.setattr(urllib.request, "urlopen", mixed_urlopen)
    report_path = tmp_path / "report_groq.md"
    final_state = run_research_pipeline(
        question="Does treatment improve outcome_score?",
        data_path="data/sample_study.csv",
        output_path=str(report_path),
        provider_name="auto",
    )

    assert final_state["llm_usage"]["research_lead"]["provider"] == "groq"
    assert final_state["llm_usage"]["hypothesis"]["provider"] == "mock"
    text = report_path.read_text(encoding="utf-8")
    assert "## 7. LLM Provider Usage" in text
    assert "**research_lead:** `groq`" in text
    assert "**hypothesis:** `mock`" in text
    assert "Fallback from groq" in text
