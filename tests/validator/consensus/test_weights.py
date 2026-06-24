"""Tests for the consensus orchestration (compute_consensus + incumbent)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

import bittensor as bt
import pytest

from validation.validator.consensus.gossip import sign_scores
from validation.validator.consensus.weights import compute_consensus, current_incumbent


@dataclass
class FakeAxon:
    ip: str
    port: int


class FakeMetagraph:
    def __init__(self, hotkeys, stake, permits, axons, incentive=None):
        self.hotkeys = hotkeys
        self.S = stake
        self.validator_permit = permits
        self.axons = axons
        self.I = incentive


class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload


class _RoutingClient:
    """Returns a per-URL canned response (keyed by host)."""

    def __init__(self, by_host: dict[str, object]):
        self._by_host = by_host

    async def get(self, url, timeout=None):
        for host, resp in self._by_host.items():
            if host in url:
                if isinstance(resp, Exception):
                    raise resp
                return resp
        return _Resp(404, {})


def test_current_incumbent_is_max_incentive():
    mg = FakeMetagraph(
        hotkeys=["v", "minerA", "minerB"], stake=[1, 0, 0],
        permits=[True, False, False], axons=None, incentive=[0.0, 0.2, 0.7],
    )
    assert current_incumbent(mg) == "minerB"


def test_current_incumbent_none_when_no_incentive():
    mg = FakeMetagraph(["a"], [1], [True], None, incentive=None)
    assert current_incumbent(mg) is None
    mg2 = FakeMetagraph(["a"], [1], [True], None, incentive=[0.0])
    assert current_incumbent(mg2) is None  # all-zero incentive → no incumbent


def test_compute_consensus_quorum_and_winner():
    self_kp = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    peer_kp = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())

    mg = FakeMetagraph(
        hotkeys=[self_kp.ss58_address, peer_kp.ss58_address, "minerA", "minerB"],
        stake=[6000.0, 4000.0, 0.0, 0.0],
        permits=[True, True, False, False],
        axons=[FakeAxon("0.0.0.0", 0),          # self: no axon (uses local)
               FakeAxon("10.0.0.2", 8010),       # peer
               FakeAxon("1.1.1.1", 1), FakeAxon("2.2.2.2", 1)],
        incentive=[0.0, 0.0, 0.0, 0.0],
    )
    # peer's signed report
    peer_report = sign_scores(peer_kp, run_id="run-9", family_id="general_chat",
                              scores={"minerA": 0.82, "minerB": 0.40}, timestamp="t")
    client = _RoutingClient({"10.0.0.2": _Resp(200, peer_report)})

    result = asyncio.run(compute_consensus(
        metagraph=mg, http_client=client, self_hotkey=self_kp.ss58_address,
        run_id="run-9", family_id="general_chat",
        local_scores={"minerA": 0.80, "minerB": 0.42},
        min_stake=0.0, margin=0.05, quorum_fraction=0.5,
    ))
    assert result.quorum_met is True            # self(6000)+peer(4000)=10000 of 10000
    assert result.n_reports == 2
    # stake-weighted median per miner: minerA {0.80@6000, 0.82@4000} → 0.80;
    # minerB {0.42@6000, 0.40@4000} → 0.42 → winner minerA
    assert result.winner == "minerA"
    assert result.weights_by_hotkey == {"minerA": 1.0}


def test_compute_consensus_no_quorum_holds():
    self_kp = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    mg = FakeMetagraph(
        hotkeys=[self_kp.ss58_address, "peerHotkey", "minerA"],
        stake=[2000.0, 8000.0, 0.0],   # self only 2000 of 10000; peer unreachable
        permits=[True, True, False],
        axons=[FakeAxon("0.0.0.0", 0), FakeAxon("10.0.0.5", 8010), FakeAxon("1.1.1.1", 1)],
        incentive=[0, 0, 0],
    )
    client = _RoutingClient({"10.0.0.5": ConnectionError("down")})  # peer unreachable
    result = asyncio.run(compute_consensus(
        metagraph=mg, http_client=client, self_hotkey=self_kp.ss58_address,
        run_id="run-9", family_id="general_chat", local_scores={"minerA": 0.9},
        quorum_fraction=0.5,
    ))
    # only self's 2000 stake (20%) < 50% quorum → hold, no winner
    assert result.quorum_met is False
    assert result.winner is None
    assert result.weights_by_hotkey == {}


def test_compute_consensus_incumbent_hysteresis():
    self_kp = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    mg = FakeMetagraph(
        hotkeys=[self_kp.ss58_address, "minerA", "minerB"],
        stake=[10000.0, 0.0, 0.0],
        permits=[True, False, False],
        axons=[FakeAxon("0.0.0.0", 0), FakeAxon("1.1.1.1", 1), FakeAxon("2.2.2.2", 1)],
        incentive=[0.0, 0.0, 0.6],   # minerB is the incumbent
    )
    client = _RoutingClient({})
    # challenger minerA only 0.03 above incumbent minerB → within margin → B holds
    result = asyncio.run(compute_consensus(
        metagraph=mg, http_client=client, self_hotkey=self_kp.ss58_address,
        run_id="run-9", family_id="general_chat",
        local_scores={"minerA": 0.71, "minerB": 0.68}, margin=0.05,
    ))
    assert result.incumbent == "minerB"
    assert result.winner == "minerB"  # hysteresis held the incumbent
