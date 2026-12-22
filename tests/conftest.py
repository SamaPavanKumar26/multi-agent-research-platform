"""Pytest configuration: block all real network calls and disable .env loading."""

from __future__ import annotations

import urllib.request

import pytest


@pytest.fixture(autouse=True)
def block_real_network_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure tests never make live HTTP requests or load a real .env / API key."""
    monkeypatch.setenv("DISABLE_DOTENV", "1")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    def _blocked_urlopen(*args, **kwargs):
        raise AssertionError("Real network calls are blocked in tests!")

    monkeypatch.setattr(urllib.request, "urlopen", _blocked_urlopen)
