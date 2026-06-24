"""Engine.py oracle-enrichment integration helpers.

Covers the building blocks ``_enrich_task_oracle``,
``_fetch_ledger_tools``, and ``_build_oracle_layer``. These are the
units the validator's ``_evaluate_task`` and ``_judge_miner`` consume
to wire oracle enrichment + composite scoring; the full closure
chain is exercised end-to-end in production smoke — mocking the
closure's many captured dependencies isn't worth the test friction.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

import validation.validator.engine as engine
from validation.validator.engine import (
    _build_oracle_layer,
    _enrich_task_oracle,
    _fetch_ledger_tools,
    _should_use_cached_baseline,
)
from validation.validator.oracles.base import OracleGrounding
from validation.validator.reconciler import ReconciledOracle, Reconciler


pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("exec_mode,cached,expected", [
    ("owner", {"response_text": "ref"}, True),    # owner mode: cache is a fine optimization
    ("owner", None, False),                         # nothing to use
    ("owner", {}, False),                           # empty payload
    ("local", {"response_text": "ref"}, False),     # decentralized: NEVER trust owner's baseline
    ("local", None, False),
])
async def test_should_use_cached_baseline_blocks_owner_grading_in_local_mode(
    monkeypatch, exec_mode, cached, expected,
):
    # In local exec the grading reference must be validator-independent, so the
    # owner-supplied cached baseline is rejected even when present.
    monkeypatch.setattr(engine, "_EXEC_MODE", exec_mode)
    assert _should_use_cached_baseline(cached) is expected


def _stub_signer(token: str = "hk-test-validator") -> SimpleNamespace:
    """Minimal signer stub. Returns a fixed Authorization header so the
    test handlers can confirm the request was hotkey-signed."""
    return SimpleNamespace(
        signed_headers=lambda method, path, body_hash: {
            "Authorization": f"Hotkey {token}",
            "X-Eirel-Hotkey": token,
        },
        hotkey=token,
    )


# -- _enrich_task_oracle --------------------------------------------------


def _task(*, oracle_source: str | None = None, **expected_output) -> SimpleNamespace:
    """Build the duck-typed task_obj the validator engine creates."""
    return SimpleNamespace(
        task_id="t-1",
        prompt="What is 2+2?",
        turns=None,
        category="factual",
        expected_output=expected_output,
        oracle_source=oracle_source,
    )


async def test_deterministic_path_wraps_pool_answer():
    """``oracle_source=deterministic`` (or unset) builds a
    ReconciledOracle from the task's pre-baked expected_output —
    no LLM calls, no fanout, no reconciler needed."""
    task = _task(answer="4")
    rec = await _enrich_task_oracle(task, fanout=None, reconciler=None)
    assert rec.oracle_status == "deterministic"
    assert rec.expected_claims == ["4"]


async def test_unset_oracle_source_treated_as_deterministic():
    task = _task(oracle_source=None, answer="4")
    rec = await _enrich_task_oracle(task, fanout=None, reconciler=None)
    assert rec.oracle_status == "deterministic"


async def test_three_oracle_without_layer_falls_back_to_disputed():
    """Operator forgot to configure oracle creds — three_oracle items
    surface as ``disputed`` with the template floor preserved instead
    of crashing the run."""
    task = _task(oracle_source="three_oracle")
    rec = await _enrich_task_oracle(task, fanout=None, reconciler=None)
    assert rec.oracle_status == "disputed"
    assert rec.expected_claims == []
    assert rec.disagreement_note == "oracle_layer_not_configured"


async def test_three_oracle_with_mocked_layer_runs_fanout_and_reconciler():
    """Happy path: fanout returns 3 OK groundings, reconciler emits
    consensus claims; expected_claims surface on the result."""

    class _StubFanout:
        vendors = ["openai", "gemini", "grok"]

        async def run(self, ctx):
            return [
                OracleGrounding(vendor="openai", status="ok", raw_text="Paris"),
                OracleGrounding(vendor="gemini", status="ok", raw_text="Paris"),
                OracleGrounding(vendor="grok", status="ok", raw_text="Paris"),
            ]

    class _StubReconciler:
        async def reconcile(self, *, prompt, groundings):
            return ReconciledOracle(
                expected_claims=["Paris is the capital"],
                oracle_status="consensus",
                consensus_claims=["Paris is the capital"],
            )

    task = _task(oracle_source="three_oracle")
    rec = await _enrich_task_oracle(
        task, fanout=_StubFanout(), reconciler=_StubReconciler(),
    )
    assert rec.oracle_status == "consensus"
    assert rec.expected_claims == ["Paris is the capital"]


async def test_three_oracle_passes_web_search_flag_to_context():
    """The OracleContext built by ``_enrich_task_oracle`` must carry
    ``web_search`` so each oracle's produce_grounding picks the right
    transport (Responses API vs chat-completions). Without this the
    deterministic-task pairwise reference would always pay the
    $10/1k web-search adder."""
    captured: dict = {}

    class _CaptureFanout:
        vendors = ["openai", "gemini", "grok"]

        async def run(self, ctx):
            captured["web_search"] = ctx.web_search
            return [
                OracleGrounding(vendor="openai", status="ok", raw_text="x"),
                OracleGrounding(vendor="gemini", status="ok", raw_text="x"),
            ]

    class _PassThroughReconciler:
        async def reconcile(self, *, prompt, groundings):
            return ReconciledOracle(
                expected_claims=["x"],
                oracle_status="consensus",
            )

    task = _task(oracle_source="three_oracle")
    await _enrich_task_oracle(
        task, fanout=_CaptureFanout(), reconciler=_PassThroughReconciler(),
        web_search=False,
    )
    assert captured["web_search"] is False


# -- Deterministic path with single-vendor pairwise reference --------------


async def test_deterministic_with_pairwise_vendor_attaches_llm_reference():
    """For deterministic tasks, _enrich_task_oracle now calls ONE
    oracle (the configured pairwise vendor) so the pairwise judge has
    a frontier-LLM reference to compare miner against — not just the
    bare pool gold token."""
    captured: dict = {}

    class _SingleVendorFanout:
        vendors = ["openai", "gemini", "grok"]

        async def run_single(self, vendor: str, ctx):
            captured["vendor"] = vendor
            captured["web_search"] = ctx.web_search
            return OracleGrounding(
                vendor=vendor, status="ok",
                raw_text="Paris is the capital, located in northern France.",
                cost_usd=0.0123,
                citations=("https://example.org/france",),
            )

    task = _task(oracle_source="deterministic", answer="Paris")
    rec = await _enrich_task_oracle(
        task,
        fanout=_SingleVendorFanout(),
        reconciler=None,  # not consulted for deterministic tasks
        pairwise_vendor="gemini",
        web_search=True,
    )
    assert captured["vendor"] == "gemini"
    assert captured["web_search"] is True
    # Status stays "deterministic" — the pool gold IS still the truth
    # for outcome scoring; the LLM ref is solely for pairwise.
    assert rec.oracle_status == "deterministic"
    # Gold preserved.
    assert rec.expected_claims == ["Paris"]
    # LLM reference + cost stamped on for the pairwise selector.
    assert rec.vendor_answers == {
        "gemini": "Paris is the capital, located in northern France.",
    }
    assert rec.vendor_costs == {"gemini": 0.0123}
    assert rec.vendor_citations == {
        "gemini": ["https://example.org/france"],
    }


async def test_deterministic_when_pairwise_vendor_errors_falls_through():
    """Pairwise-reference call errors (rate limit, timeout, bad key)
    → fall back to the bare pool gold. No raise, no missing data."""
    class _ErroringFanout:
        vendors = ["openai", "gemini", "grok"]

        async def run_single(self, vendor: str, ctx):
            return OracleGrounding(
                vendor=vendor, status="error",
                error_msg="rate limited",
            )

    task = _task(oracle_source="deterministic", answer="Paris")
    rec = await _enrich_task_oracle(
        task,
        fanout=_ErroringFanout(),
        reconciler=None,
        pairwise_vendor="openai",
    )
    # Bare deterministic ReconciledOracle — no vendor_answers stamped.
    assert rec.oracle_status == "deterministic"
    assert rec.expected_claims == ["Paris"]
    assert rec.vendor_answers == {}


async def test_deterministic_when_oracle_layer_unconfigured_returns_bare():
    """Operator hasn't wired the 3-oracle layer at all — deterministic
    tasks still work, just without the LLM pairwise reference. No
    extra cost, no crash."""
    task = _task(oracle_source="deterministic", answer="Paris")
    rec = await _enrich_task_oracle(
        task,
        fanout=None,
        reconciler=None,
        pairwise_vendor="openai",
    )
    assert rec.oracle_status == "deterministic"
    assert rec.expected_claims == ["Paris"]
    assert rec.vendor_answers == {}


async def test_deterministic_when_pairwise_vendor_not_configured():
    """Operator only configured 2 of 3 oracles AND the pairwise
    reference vendor isn't one of them. Falls through cleanly to
    the bare deterministic gold (no fallback to a different vendor —
    pairwise selection is explicit operator config)."""
    class _PartialFanout:
        vendors = ["openai", "gemini"]  # no grok configured

        async def run_single(self, vendor: str, ctx):
            raise AssertionError("should not be called")

    task = _task(oracle_source="deterministic", answer="Paris")
    rec = await _enrich_task_oracle(
        task,
        fanout=_PartialFanout(),
        reconciler=None,
        pairwise_vendor="grok",
    )
    assert rec.oracle_status == "deterministic"
    assert rec.vendor_answers == {}


# -- _fetch_ledger_tools --------------------------------------------------


def _patch_engine_async_client(transport: httpx.MockTransport):
    """Replace ``engine.httpx.AsyncClient`` with one that always uses
    the given mock transport. ``patch.object`` on the class itself
    keeps the constructor's other kwargs (e.g. ``timeout``) intact."""

    real = httpx.AsyncClient

    class _Fake(real):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    from validation.validator import engine as _engine
    return patch.object(_engine.httpx, "AsyncClient", _Fake)


async def test_fetch_ledger_tools_happy_path():
    """Owner-api returns a ledger; helper extracts unique tool names
    in arrival order. Request is hotkey-signed."""
    captured_headers: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "job_id": "job-abc",
                "n_calls": 3,
                "tool_calls": [
                    {"tool_name": "web_search"},
                    {"tool_name": "url_fetch"},
                    {"tool_name": "web_search"},  # duplicate — dedup
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    with _patch_engine_async_client(transport):
        tools = await _fetch_ledger_tools(
            "job-abc", owner_url="http://owner.test", signer=_stub_signer(),
        )
    assert captured_headers.get("authorization") == "Hotkey hk-test-validator"
    assert tools == ["web_search", "url_fetch"]


async def test_fetch_ledger_tools_no_job_id_returns_empty():
    tools = await _fetch_ledger_tools(
        "", owner_url="http://owner.test", signer=_stub_signer(),
    )
    assert tools == []


async def test_fetch_ledger_tools_5xx_returns_empty():
    """Owner-api error → empty list (composite gets 0
    tool_attestation_factor for tasks where required_tool is set —
    fail-safe behavior)."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "transient"})

    transport = httpx.MockTransport(handler)
    with _patch_engine_async_client(transport):
        tools = await _fetch_ledger_tools(
            "job-abc", owner_url="http://owner.test", signer=_stub_signer(),
        )
    assert tools == []


async def test_fetch_ledger_tools_network_error_returns_empty():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("simulated")

    transport = httpx.MockTransport(handler)
    with _patch_engine_async_client(transport):
        tools = await _fetch_ledger_tools(
            "job-abc", owner_url="http://owner.test", signer=_stub_signer(),
        )
    assert tools == []


async def test_fetch_ledger_tools_empty_ledger():
    """Job had no tool calls — empty list, no error."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"job_id": "job-x", "n_calls": 0, "tool_calls": []},
        )

    transport = httpx.MockTransport(handler)
    with _patch_engine_async_client(transport):
        tools = await _fetch_ledger_tools(
            "job-x", owner_url="http://owner.test", signer=_stub_signer(),
        )
    assert tools == []


# -- _build_oracle_layer --------------------------------------------------


def test_build_oracle_layer_returns_none_when_no_creds(monkeypatch):
    """Without any provider creds configured, the layer returns
    (None, None). All three_oracle items will fall back to disputed
    in ``_enrich_task_oracle``."""
    for prefix in (
        "EIREL_VALIDATOR_ORACLE_OPENAI_",
        "EIREL_VALIDATOR_ORACLE_GEMINI_",
        "EIREL_VALIDATOR_ORACLE_GROK_",
        "EIREL_VALIDATOR_RECONCILER_",
    ):
        for suffix in ("BASE_URL", "API_KEY", "MODEL"):
            monkeypatch.delenv(f"{prefix}{suffix}", raising=False)
    fanout, reconciler = _build_oracle_layer()
    assert fanout is None
    assert reconciler is None


def test_build_oracle_layer_returns_none_when_only_one_oracle_configured(monkeypatch):
    """Only OpenAI configured, no Gemini/Grok → fewer than 2 oracles,
    layer returns None (plurality voting not possible with 1 vote)."""
    for prefix in (
        "EIREL_VALIDATOR_ORACLE_GEMINI_",
        "EIREL_VALIDATOR_ORACLE_GROK_",
    ):
        for suffix in ("BASE_URL", "API_KEY", "MODEL"):
            monkeypatch.delenv(f"{prefix}{suffix}", raising=False)
    monkeypatch.setenv(
        "EIREL_VALIDATOR_ORACLE_OPENAI_BASE_URL", "http://openai.test",
    )
    monkeypatch.setenv("EIREL_VALIDATOR_ORACLE_OPENAI_API_KEY", "tok")
    monkeypatch.setenv("EIREL_VALIDATOR_ORACLE_OPENAI_MODEL", "gpt-5.4")
    monkeypatch.setenv(
        "EIREL_VALIDATOR_RECONCILER_BASE_URL", "http://chutes.test",
    )
    monkeypatch.setenv("EIREL_VALIDATOR_RECONCILER_API_KEY", "tok")
    monkeypatch.setenv(
        "EIREL_VALIDATOR_RECONCILER_MODEL", "zai-org/GLM-5.1-TEE",
    )
    fanout, reconciler = _build_oracle_layer()
    assert fanout is None
    assert reconciler is None


def test_build_oracle_layer_succeeds_with_two_oracles_plus_reconciler(monkeypatch):
    """Two oracles + reconciler all configured → layer comes up.
    Grok missing is the realistic case (Grok had more downtime
    historically); fanout still works with 2-of-3."""
    monkeypatch.delenv("EIREL_VALIDATOR_ORACLE_GROK_BASE_URL", raising=False)
    monkeypatch.delenv("EIREL_VALIDATOR_ORACLE_GROK_API_KEY", raising=False)
    monkeypatch.setenv(
        "EIREL_VALIDATOR_ORACLE_OPENAI_BASE_URL", "http://openai.test",
    )
    monkeypatch.setenv("EIREL_VALIDATOR_ORACLE_OPENAI_API_KEY", "tok")
    monkeypatch.setenv("EIREL_VALIDATOR_ORACLE_OPENAI_MODEL", "gpt-5.4")
    monkeypatch.setenv(
        "EIREL_VALIDATOR_ORACLE_GEMINI_BASE_URL", "http://gemini.test",
    )
    monkeypatch.setenv("EIREL_VALIDATOR_ORACLE_GEMINI_API_KEY", "tok")
    monkeypatch.setenv(
        "EIREL_VALIDATOR_ORACLE_GEMINI_MODEL", "gemini-3.1-pro-preview",
    )
    monkeypatch.setenv(
        "EIREL_VALIDATOR_RECONCILER_BASE_URL", "http://chutes.test",
    )
    monkeypatch.setenv("EIREL_VALIDATOR_RECONCILER_API_KEY", "tok")
    monkeypatch.setenv(
        "EIREL_VALIDATOR_RECONCILER_MODEL", "zai-org/GLM-5.1-TEE",
    )
    fanout, reconciler = _build_oracle_layer()
    assert fanout is not None
    assert reconciler is not None
    assert fanout.vendors == ["openai", "gemini"]


def test_build_oracle_layer_returns_none_when_reconciler_missing(monkeypatch):
    """All 3 oracles configured but no reconciler creds → no layer.
    Reconciler is the synthesis step; without it the oracles are
    unusable."""
    for prefix in (
        "EIREL_VALIDATOR_ORACLE_OPENAI_",
        "EIREL_VALIDATOR_ORACLE_GEMINI_",
        "EIREL_VALIDATOR_ORACLE_GROK_",
    ):
        monkeypatch.setenv(f"{prefix}BASE_URL", "http://test")
        monkeypatch.setenv(f"{prefix}API_KEY", "tok")
        monkeypatch.setenv(f"{prefix}MODEL", "test-model")
    monkeypatch.delenv("EIREL_VALIDATOR_RECONCILER_BASE_URL", raising=False)
    monkeypatch.delenv("EIREL_VALIDATOR_RECONCILER_API_KEY", raising=False)
    fanout, reconciler = _build_oracle_layer()
    assert fanout is None
    assert reconciler is None
