"""Tests for signed score gossip — authenticity + metagraph identity binding."""
from __future__ import annotations

import asyncio

import bittensor as bt
import pytest

from validation.validator.consensus.aggregate import ValidatorReport
from validation.validator.consensus.discovery import ValidatorInfo
from validation.validator.consensus.gossip import (
    collect_reports,
    consensus_scores_path,
    fetch_peer,
    sign_scores,
    verify_report,
)


@pytest.fixture
def keypair():
    return bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())


# ── sign / verify ────────────────────────────────────────────────────────────

def test_sign_then_verify_roundtrip(keypair):
    report = sign_scores(
        keypair, run_id="run-9", family_id="general_chat",
        scores={"m1": 0.8, "m2": 0.30000000000000004}, timestamp="2026-06-24T00:00:00Z",
    )
    assert report["validator_hotkey"] == keypair.ss58_address
    assert verify_report(report) is True


def test_verify_rejects_tampered_scores(keypair):
    report = sign_scores(keypair, run_id="run-9", family_id="f",
                         scores={"m1": 0.5}, timestamp="t")
    report["scores"]["m1"] = 0.99  # forge a higher score after signing
    assert verify_report(report) is False


def test_verify_rejects_wrong_hotkey(keypair):
    other = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    report = sign_scores(keypair, run_id="r", family_id="f", scores={"m": 0.5}, timestamp="t")
    report["validator_hotkey"] = other.ss58_address  # claim someone else signed
    assert verify_report(report) is False


def test_verify_rejects_garbage():
    assert verify_report({}) is False
    assert verify_report({"validator_hotkey": "x", "signature": "0xzz",
                          "run_id": "r", "family_id": "f", "timestamp": "t",
                          "scores": {}}) is False


# ── fetch_peer (fake HTTP client) ────────────────────────────────────────────

class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload


class _Client:
    def __init__(self, resp):
        self._resp = resp
        self.calls = []

    async def get(self, url, timeout=None):
        self.calls.append(url)
        if isinstance(self._resp, Exception):
            raise self._resp
        return self._resp


def _signed(keypair, run_id="run-9", family_id="general_chat", scores=None):
    return sign_scores(keypair, run_id=run_id, family_id=family_id,
                       scores=scores or {"m1": 0.7}, timestamp="t")


def test_fetch_peer_happy_path(keypair):
    report = _signed(keypair)
    vinfo = ValidatorInfo(keypair.ss58_address, 3, 5000.0, "10.0.0.2", 8010)
    client = _Client(_Resp(200, report))
    out = asyncio.run(fetch_peer(client, vinfo, run_id="run-9", family_id="general_chat"))
    assert isinstance(out, ValidatorReport)
    assert out.hotkey == keypair.ss58_address and out.stake == 5000.0
    assert out.scores == {"m1": 0.7}
    assert client.calls == ["http://10.0.0.2:8010" + consensus_scores_path("run-9")]


def test_fetch_peer_rejects_hotkey_mismatch(keypair):
    # axon claims hotkey X but the served report is signed by keypair → reject
    report = _signed(keypair)
    vinfo = ValidatorInfo("5SomeOtherValidatorHotkey", 3, 5000.0, "10.0.0.2", 8010)
    out = asyncio.run(fetch_peer(_Client(_Resp(200, report)), vinfo,
                                 run_id="run-9", family_id="general_chat"))
    assert out is None


def test_fetch_peer_rejects_wrong_run(keypair):
    report = _signed(keypair, run_id="run-8")
    vinfo = ValidatorInfo(keypair.ss58_address, 3, 5000.0, "10.0.0.2", 8010)
    out = asyncio.run(fetch_peer(_Client(_Resp(200, report)), vinfo,
                                 run_id="run-9", family_id="general_chat"))
    assert out is None


def test_fetch_peer_handles_non200_and_errors(keypair):
    vinfo = ValidatorInfo(keypair.ss58_address, 3, 5000.0, "10.0.0.2", 8010)
    assert asyncio.run(fetch_peer(_Client(_Resp(503, {})), vinfo,
                                  run_id="r", family_id="f")) is None
    assert asyncio.run(fetch_peer(_Client(RuntimeError("conn refused")), vinfo,
                                  run_id="r", family_id="f")) is None


def test_fetch_peer_skips_unservable(keypair):
    vinfo = ValidatorInfo(keypair.ss58_address, 3, 5000.0, "0.0.0.0", 0)
    # should not even attempt the call
    client = _Client(_Resp(200, _signed(keypair)))
    assert asyncio.run(fetch_peer(client, vinfo, run_id="r", family_id="f")) is None
    assert client.calls == []


# ── collect_reports: self (local) + verified peers ───────────────────────────

def test_collect_reports_self_plus_peers(keypair):
    peer_kp = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    peer_report = _signed(peer_kp, scores={"m1": 0.6, "m2": 0.4})
    validators = [
        ValidatorInfo(keypair.ss58_address, 0, 7000.0, "0.0.0.0", 0),     # self (no axon)
        ValidatorInfo(peer_kp.ss58_address, 1, 3000.0, "10.0.0.9", 8010),  # peer
    ]
    client = _Client(_Resp(200, peer_report))
    reports = asyncio.run(collect_reports(
        client=client, validators=validators,
        self_hotkey=keypair.ss58_address, self_scores={"m1": 0.9, "m2": 0.1},
        run_id="run-9", family_id="general_chat",
    ))
    by_hk = {r.hotkey: r for r in reports}
    assert by_hk[keypair.ss58_address].stake == 7000.0       # self stake from metagraph
    assert by_hk[keypair.ss58_address].scores == {"m1": 0.9, "m2": 0.1}  # self from local
    assert by_hk[peer_kp.ss58_address].stake == 3000.0       # peer stake from metagraph
    assert by_hk[peer_kp.ss58_address].scores == {"m1": 0.6, "m2": 0.4}  # peer from gossip


# ── anti-equivocation: scores must match the peer's on-chain commitment ───────

def test_fetch_peer_rejects_equivocation_when_commitment_required(keypair):
    from validation.validator.consensus.commitment import build_commitment_payload
    # Peer COMMITTED scores {m1: 0.7} but SERVES {m1: 0.99} (validly signed) →
    # with enforcement on, the mismatch vs its on-chain commitment drops it.
    served = _signed(keypair, scores={"m1": 0.99})
    committed = build_commitment_payload(run_id="run-9", family_id="general_chat", scores={"m1": 0.7})
    vinfo = ValidatorInfo(keypair.ss58_address, 3, 5000.0, "10.0.0.2", 8010)
    client = _Client(_Resp(200, served))
    # rejected under enforcement
    assert asyncio.run(fetch_peer(
        client, vinfo, run_id="run-9", family_id="general_chat",
        committed_payload=committed, require_commitment=True,
    )) is None
    # but accepted when enforcement is off (rollout) — signature still valid
    out = asyncio.run(fetch_peer(
        _Client(_Resp(200, served)), vinfo, run_id="run-9", family_id="general_chat",
        committed_payload=committed, require_commitment=False,
    ))
    assert isinstance(out, ValidatorReport)


def test_fetch_peer_accepts_when_scores_match_commitment(keypair):
    from validation.validator.consensus.commitment import build_commitment_payload
    served = _signed(keypair, scores={"m1": 0.7})
    committed = build_commitment_payload(run_id="run-9", family_id="general_chat", scores={"m1": 0.7})
    vinfo = ValidatorInfo(keypair.ss58_address, 3, 5000.0, "10.0.0.2", 8010)
    out = asyncio.run(fetch_peer(
        _Client(_Resp(200, served)), vinfo, run_id="run-9", family_id="general_chat",
        committed_payload=committed, require_commitment=True,
    ))
    assert isinstance(out, ValidatorReport) and out.scores == {"m1": 0.7}


def test_collect_reports_drops_uncommitted_peer_under_enforcement(keypair):
    # Peer has NO on-chain commitment → dropped under enforcement; self survives.
    peer_kp = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    validators = [
        ValidatorInfo(keypair.ss58_address, 0, 7000.0, "0.0.0.0", 0),     # self
        ValidatorInfo(peer_kp.ss58_address, 1, 3000.0, "10.0.0.9", 8010),  # peer (uncommitted)
    ]
    client = _Client(_Resp(200, _signed(peer_kp, scores={"m1": 0.6})))
    reports = asyncio.run(collect_reports(
        client=client, validators=validators,
        self_hotkey=keypair.ss58_address, self_scores={"m1": 0.9},
        run_id="run-9", family_id="general_chat",
        commitments={},  # no commitments known
        require_commitment=True,
    ))
    assert [r.hotkey for r in reports] == [keypair.ss58_address]  # only self
