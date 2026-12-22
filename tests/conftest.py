"""Pytest configuration: block all real network calls during tests."""

from __future__ import annotations

import urllib.request

import pytest


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure tests never make live HTTP requests."""

    def _blocked_urlopen(*args, **kwargs):
        raise AssertionError("Real network calls are blocked in tests!")

    monkeypatch.setattr(urllib.request, "urlopen", _blocked_urlopen)
