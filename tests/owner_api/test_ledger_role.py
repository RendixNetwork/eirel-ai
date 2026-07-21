"""Tests for the ledger-only owner-api role (validator-local attestation sink).

Importing control_plane.owner_api.app in the default role only registers routes
(no DB/k8s), so the local read-auth helper can be unit-tested in-process. Full
app construction in each role is smoke-checked in isolated subprocesses (see
test_ledger_role_subprocess.py-style asserts run from the verification step).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from control_plane.owner_api.app import _ledger_read_auth


def _req(authorization: str | None = None) -> SimpleNamespace:
    headers = {"Authorization": authorization} if authorization is not None else {}
    return SimpleNamespace(headers=headers)


def test_ledger_read_auth_allows_when_no_token(monkeypatch):
    monkeypatch.delenv("EIREL_LOCAL_LEDGER_TOKEN", raising=False)
    monkeypatch.delenv("EIREL_TOOL_LEDGER_TOKEN", raising=False)
    assert asyncio.run(_ledger_read_auth(_req())) == "local-ledger"


def test_ledger_read_auth_accepts_matching_bearer(monkeypatch):
    monkeypatch.setenv("EIREL_LOCAL_LEDGER_TOKEN", "s3cret")
    assert asyncio.run(_ledger_read_auth(_req("Bearer s3cret"))) == "local-ledger"


def test_ledger_read_auth_rejects_wrong_or_missing_bearer(monkeypatch):
    monkeypatch.setenv("EIREL_LOCAL_LEDGER_TOKEN", "s3cret")
    for bad in (None, "Bearer nope", "s3cret", ""):
        with pytest.raises(Exception) as exc:
            asyncio.run(_ledger_read_auth(_req(bad)))
        assert getattr(exc.value, "status_code", None) == 401


def test_ledger_read_auth_falls_back_to_tool_ledger_token(monkeypatch):
    monkeypatch.delenv("EIREL_LOCAL_LEDGER_TOKEN", raising=False)
    monkeypatch.setenv("EIREL_TOOL_LEDGER_TOKEN", "ledger-tok")
    assert asyncio.run(_ledger_read_auth(_req("Bearer ledger-tok"))) == "local-ledger"
