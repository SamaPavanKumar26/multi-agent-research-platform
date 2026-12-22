"""Typed shared state for the multi-agent research platform."""

from __future__ import annotations

from typing import Any, TypedDict


class ResearchState(TypedDict, total=False):
    """Single typed shared state passed across all LangGraph nodes."""

    question: str
    literature_topic: str | None
    data_path: str
    output_path: str
    provider_name: str

    lead_plan: dict[str, Any]
    literature_summary: dict[str, Any]
    data_profile: dict[str, Any]
    hypotheses: list[dict[str, Any]]
    experiment_results: list[dict[str, Any]]

    critic_feedback: str
    critic_approved: bool
    retry_count: int
    max_retries: int

    report_markdown: str
    execution_log: list[str]
    llm_usage: dict[str, dict[str, str | None]]
