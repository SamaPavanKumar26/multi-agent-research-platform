"""arXiv API client with query building, persistent rate limiting, timeout, caching, and offline fallback."""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
DEFAULT_CACHE_DIR = Path(".cache/arxiv")
MIN_REQUEST_INTERVAL_SEC = 3.0
DEFAULT_TIMEOUT_SEC = 10.0

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "between", "by", "can",
        "do", "does", "for", "from", "has", "have", "how", "in", "is", "it",
        "of", "on", "or", "that", "the", "this", "to", "was", "were", "what",
        "when", "where", "which", "who", "why", "will", "with",
    }
)

_UNITS_CODES_AND_GENERIC = frozenset(
    {
        # Units & column codes
        "usd", "eur", "ms", "sec", "pct", "kg", "cm", "mm", "hr", "hrs", "id",
        "col", "var", "num", "val",
        # Generic research/question verbs & comparison words
        "variant", "group", "groups", "increase", "increases", "decrease",
        "decreases", "improve", "improves", "affect", "affects", "effect",
        "effects", "mean", "means", "difference", "higher", "lower", "more",
        "less", "check", "test", "testing", "data", "dataset", "score",
        "value", "values", "study",
    }
)


def _clean_ws(text: str | None) -> str:
    return " ".join((text or "").split())


def extract_query_terms(
    text: str,
    max_terms: int = 6,
    is_topic: bool = False,
) -> list[str]:
    """Extract search terms, preserving quoted phrases and 'A/B testing'.

    When is_topic=True, generic-word filtering is skipped so user-specified
    topics (such as 'A/B testing online revenue') are preserved intact.
    """
    working = text
    phrases: list[str] = []

    # Preserve explicit quoted phrases first
    def _capture_quoted(match: re.Match[str]) -> str:
        phrase = _clean_ws(match.group(1))
        if phrase:
            phrases.append(f'"{phrase}"')
        return " "

    working = re.sub(r'"([^"]+)"', _capture_quoted, working)

    # Preserve "A/B testing" (case-insensitive) as a quoted phrase
    def _capture_ab(match: re.Match[str]) -> str:
        phrases.append('"A/B testing"')
        return " "

    working = re.sub(r"\ba/b\s+testing\b", _capture_ab, working, flags=re.IGNORECASE)

    # Split remaining text on underscores and camelCase boundaries
    spaced = working.replace("_", " ")
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", spaced)
    tokens = re.findall(r"[a-z0-9]+", spaced.lower())

    keywords: list[str] = list(dict.fromkeys(phrases))
    for tok in tokens:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        if not is_topic and tok in _UNITS_CODES_AND_GENERIC:
            continue
        if tok not in keywords:
            keywords.append(tok)
        if len(keywords) >= max_terms:
            break
    return keywords


def format_arxiv_query(terms: list[str]) -> str:
    """Format terms to search titles and abstracts (ti: and abs:) joined with AND."""
    if not terms:
        return "(ti:statistics OR abs:statistics)"
    return " AND ".join(f"(ti:{t} OR abs:{t})" for t in terms)


def build_arxiv_query(
    question: str,
    max_terms: int = 6,
    is_topic: bool = False,
) -> str:
    """Build a concise arXiv title/abstract search query from a question or topic."""
    return format_arxiv_query(
        extract_query_terms(question, max_terms=max_terms, is_topic=is_topic)
    )


def parse_arxiv_atom(xml_text: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Parse arXiv Atom XML into up to max_results verbatim paper dicts."""
    root = ET.fromstring(xml_text)
    papers: list[dict[str, Any]] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        if len(papers) >= max_results:
            break
        title = _clean_ws(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
        abstract = _clean_ws(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))
        url = _clean_ws(entry.findtext("atom:id", default="", namespaces=ATOM_NS))
        published = _clean_ws(entry.findtext("atom:published", default="", namespaces=ATOM_NS))
        year = published[:4] if len(published) >= 4 and published[:4].isdigit() else "N/A"

        authors = [
            _clean_ws(a.findtext("atom:name", default="", namespaces=ATOM_NS))
            for a in entry.findall("atom:author", ATOM_NS)
        ]
        authors = [a for a in authors if a]

        if not title and not url:
            continue

        papers.append(
            {
                "title": title,
                "authors": authors,
                "year": year,
                "abstract": abstract,
                "url": url,
                "label": "possibly related",
            }
        )

    return papers


def _default_fetch(url: str, timeout: float) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MultiAgentResearchPlatform/1.0 (arXiv API client)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _respect_persistent_rate_limit(
    rate_limit_file: Path,
    min_interval_sec: float,
) -> None:
    """Enforce rate limit across separate CLI runs and retries using a timestamp file."""
    if min_interval_sec <= 0:
        return

    now = time.time()
    if rate_limit_file.exists():
        try:
            last_ts = float(rate_limit_file.read_text(encoding="utf-8").strip())
            elapsed = now - last_ts
            if 0 <= elapsed < min_interval_sec:
                time.sleep(min_interval_sec - elapsed)
        except (OSError, ValueError):
            pass

    try:
        rate_limit_file.parent.mkdir(parents=True, exist_ok=True)
        rate_limit_file.write_text(f"{time.time():.6f}", encoding="utf-8")
    except OSError:
        pass


def search_arxiv(
    question: str,
    max_results: int = 5,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    min_interval_sec: float = MIN_REQUEST_INTERVAL_SEC,
    fetch_fn: Callable[[str, float], str] | None = None,
    is_topic: bool = False,
) -> dict[str, Any]:
    """Query arXiv with caching, persistent rate limiting, timeout, retry, and offline fallback."""
    terms = extract_query_terms(question, is_topic=is_topic)
    primary_query = format_arxiv_query(terms)
    cache_key = hashlib.sha256(f"{primary_query}|{max_results}".encode("utf-8")).hexdigest()
    cache_file = (cache_dir / f"{cache_key}.json") if cache_dir is not None else None
    rate_limit_file = (
        (cache_dir / ".last_request.txt")
        if cache_dir is not None
        else Path("/tmp/arxiv_last_request.txt")
    )

    if cache_file is not None and cache_file.exists():
        try:
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_data["cached"] = True
            return cached_data
        except (OSError, json.JSONDecodeError):
            pass

    fetcher = fetch_fn or _default_fetch

    def _run_query(query_str: str) -> list[dict[str, Any]]:
        params = urllib.parse.urlencode(
            {
                "search_query": query_str,
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending",
            }
        )
        url = f"{ARXIV_API_URL}?{params}"
        _respect_persistent_rate_limit(rate_limit_file, min_interval_sec)
        xml_text = fetcher(url, timeout)
        return parse_arxiv_atom(xml_text, max_results=max_results)

    used_query = primary_query
    try:
        papers = _run_query(primary_query)
        # If nothing returns and we have > 1 term, retry once keeping the most specific phrase(s)
        if not papers and len(terms) > 1:
            quoted_phrases = [t for t in terms if t.startswith('"') and t.endswith('"')]
            fewer_terms = quoted_phrases[:1] if quoted_phrases else terms[: max(1, len(terms) // 2)]
            fallback_query = format_arxiv_query(fewer_terms)
            if fallback_query != primary_query:
                used_query = fallback_query
                papers = _run_query(fallback_query)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ET.ParseError) as exc:
        # Never cache errors
        return {
            "status": "unavailable",
            "query": used_query,
            "cached": False,
            "papers": [],
            "note": (
                f"arXiv search unavailable ({type(exc).__name__}: {exc}). "
                "Continuing analysis without literature results."
            ),
        }

    if not papers:
        result: dict[str, Any] = {
            "status": "empty",
            "query": used_query,
            "cached": False,
            "papers": [],
            "note": "arXiv API returned 0 papers for this query (including reduced-term retry).",
        }
    else:
        result = {
            "status": "ok",
            "query": used_query,
            "cached": False,
            "papers": papers,
            "note": (
                f"Retrieved {len(papers)} paper(s) from arXiv. "
                "All papers are labelled 'possibly related' (relevance not verified) "
                "and are not claimed to support the findings."
            ),
        }

    # Cache only successful or empty responses
    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        except OSError:
            pass

    return result
