"""Tests for arXiv literature search client, caching, persistent rate limit, and report output."""

from __future__ import annotations

import urllib.error
import urllib.parse
from pathlib import Path

import pytest

import arxiv_client
from arxiv_client import build_arxiv_query, extract_query_terms, parse_arxiv_atom, search_arxiv
from main import main


FIXTURE_XML = (Path(__file__).parent / "fixtures" / "arxiv_sample.xml").read_text(encoding="utf-8")
EMPTY_XML = '<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'


def test_real_network_is_blocked() -> None:
    with pytest.raises(AssertionError, match="Real network calls are blocked"):
        search_arxiv("randomized controlled trial", cache_dir=None, min_interval_sec=0)


def test_query_builder_splits_identifiers_and_drops_units_and_generic_words() -> None:
    terms = extract_query_terms("Does variant B increase revenue_usd and page_load_ms?")
    assert "revenue" in terms
    assert "page" in terms
    assert "load" in terms
    for dropped in ("does", "variant", "usd", "ms", "increase"):
        assert dropped not in terms

    query = build_arxiv_query("Does variant B increase revenue_usd?")
    assert "(ti:revenue OR abs:revenue)" in query
    assert "all:" not in query


def test_topic_ab_testing_online_revenue_query_and_retry(tmp_path: Path) -> None:
    topic = "A/B testing online revenue"
    terms = extract_query_terms(topic, is_topic=True)
    assert terms == ['"A/B testing"', "online", "revenue"]

    query = build_arxiv_query(topic, is_topic=True)
    assert query == (
        '(ti:"A/B testing" OR abs:"A/B testing") '
        "AND (ti:online OR abs:online) "
        "AND (ti:revenue OR abs:revenue)"
    )

    seen_queries: list[str] = []

    def fake_fetch(url: str, timeout: float) -> str:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        seen_queries.append(qs["search_query"][0])
        if len(seen_queries) == 1:
            return EMPTY_XML
        return FIXTURE_XML

    res = search_arxiv(
        topic,
        cache_dir=tmp_path,
        min_interval_sec=0,
        fetch_fn=fake_fetch,
        is_topic=True,
    )
    assert res["status"] == "ok"
    assert len(seen_queries) == 2
    assert seen_queries[0] == query
    # Retry keeps the most specific phrase ("A/B testing")
    assert seen_queries[1] == '(ti:"A/B testing" OR abs:"A/B testing")'


def test_parse_arxiv_atom_caps_at_five_and_preserves_verbatim_fields() -> None:
    papers = parse_arxiv_atom(FIXTURE_XML, max_results=5)
    assert len(papers) == 5
    first = papers[0]
    assert first["title"] == "Online Controlled Experiments for Revenue Optimization"
    assert first["authors"] == ["Alice Smith", "Bob Jones"]
    assert first["year"] == "2024"
    assert first["url"] == "https://arxiv.org/abs/2401.00001v1"
    assert "randomized A/B tests" in first["abstract"]
    assert first["label"] == "possibly related"


def test_retry_with_fewer_terms_when_empty_and_respects_rate_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    sleeps: list[float] = []
    monkeypatch.setattr(arxiv_client.time, "sleep", lambda s: sleeps.append(s))

    def fake_fetch(url: str, timeout: float) -> str:
        assert url.startswith("https://export.arxiv.org/api/query")
        assert timeout == 10.0
        calls.append(url)
        if len(calls) == 1:
            return EMPTY_XML
        return FIXTURE_XML

    res = search_arxiv(
        "online controlled experiments revenue optimization",
        cache_dir=tmp_path,
        min_interval_sec=3.0,
        fetch_fn=fake_fetch,
    )
    assert len(calls) == 2
    assert res["status"] == "ok"
    assert len(res["papers"]) == 5
    # Second request (retry) should have triggered rate-limit sleep
    assert len(sleeps) == 1 and sleeps[0] > 0


def test_persistent_rate_limit_across_separate_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(arxiv_client.time, "sleep", lambda s: sleeps.append(s))

    res1 = search_arxiv("topic alpha", cache_dir=tmp_path, min_interval_sec=3.0, fetch_fn=lambda u, t: FIXTURE_XML)
    res2 = search_arxiv("topic beta", cache_dir=tmp_path, min_interval_sec=3.0, fetch_fn=lambda u, t: FIXTURE_XML)
    assert res1["status"] == "ok"
    assert res2["status"] == "ok"
    # Second separate call reads .last_request.txt and sleeps
    assert len(sleeps) == 1 and sleeps[0] > 0


def test_cache_stores_success_and_empty_but_never_errors(tmp_path: Path) -> None:
    calls = {"n": 0}

    def ok_fetch(url: str, timeout: float) -> str:
        calls["n"] += 1
        return FIXTURE_XML

    r1 = search_arxiv("bayesian testing", cache_dir=tmp_path, min_interval_sec=0, fetch_fn=ok_fetch)
    r2 = search_arxiv("bayesian testing", cache_dir=tmp_path, min_interval_sec=0, fetch_fn=ok_fetch)
    assert r1["cached"] is False
    assert r2["cached"] is True
    assert calls["n"] == 1

    err_calls = {"n": 0}

    def failing_fetch(url: str, timeout: float) -> str:
        err_calls["n"] += 1
        raise urllib.error.URLError("offline")

    e1 = search_arxiv("offline query", cache_dir=tmp_path, min_interval_sec=0, fetch_fn=failing_fetch)
    e2 = search_arxiv("offline query", cache_dir=tmp_path, min_interval_sec=0, fetch_fn=failing_fetch)
    assert e1["status"] == "unavailable"
    assert e2["status"] == "unavailable"
    assert e1["papers"] == []
    assert err_calls["n"] == 2  # Not cached!


def test_cli_topic_and_report_rendering_with_saved_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured_queries: list[str] = []

    def fake_search(question: str, **kwargs):
        captured_queries.append(question)
        return search_arxiv(
            question,
            cache_dir=tmp_path,
            min_interval_sec=0,
            fetch_fn=lambda u, t: FIXTURE_XML,
        )

    monkeypatch.setattr("agents.literature.search_arxiv", fake_search)
    report_path = tmp_path / "report_topic.md"
    exit_code = main(
        [
            "--question",
            "Does variant B increase revenue_usd?",
            "--topic",
            "online controlled experiments",
            "--data",
            "data/ab_conversion.csv",
            "--output",
            str(report_path),
        ]
    )
    assert exit_code == 0
    assert captured_queries == ["online controlled experiments"]

    text = report_path.read_text(encoding="utf-8")
    assert "possibly related" in text
    assert "not** claimed to support the statistical findings" in text
    assert "Online Controlled Experiments for Revenue Optimization" in text
    assert "https://arxiv.org/abs/2401.00001v1" in text


def test_offline_literature_continues_and_reports_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def offline_search(question: str, **kwargs):
        def _fail(u: str, t: float) -> str:
            raise urllib.error.URLError("offline")
        return search_arxiv(question, cache_dir=tmp_path, min_interval_sec=0, fetch_fn=_fail)

    monkeypatch.setattr("agents.literature.search_arxiv", offline_search)
    report_path = tmp_path / "report_offline.md"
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
    text = report_path.read_text(encoding="utf-8")
    assert "`unavailable`" in text
    assert "Continuing analysis without literature results" in text
