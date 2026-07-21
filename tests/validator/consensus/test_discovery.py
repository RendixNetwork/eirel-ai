"""Tests for metagraph-based peer discovery (no chain connection)."""
from __future__ import annotations

from dataclasses import dataclass

from validation.validator.consensus.discovery import (
    ValidatorInfo,
    discover_validators,
    stake_by_hotkey,
)


@dataclass
class FakeAxon:
    ip: str | int
    port: int


class FakeMetagraph:
    """Duck-typed stand-in for a synced bittensor metagraph."""

    def __init__(self, hotkeys, stake, validator_permit, axons):
        self.hotkeys = hotkeys
        self.S = stake
        self.validator_permit = validator_permit
        self.axons = axons


def test_discover_filters_permit_and_stake():
    mg = FakeMetagraph(
        hotkeys=["vA", "vB", "miner", "vC"],
        stake=[10000.0, 8000.0, 50.0, 200.0],
        validator_permit=[True, True, False, True],  # miner has no permit
        axons=[FakeAxon("1.1.1.1", 8010), FakeAxon("2.2.2.2", 8010),
               FakeAxon("3.3.3.3", 8010), FakeAxon("4.4.4.4", 8010)],
    )
    vals = discover_validators(mg, min_stake=1000.0)
    # vC has permit but stake 200 < 1000 → excluded; miner has no permit
    assert [v.hotkey for v in vals] == ["vA", "vB"]
    assert vals[0].uid == 0 and vals[0].stake == 10000.0


def test_servable_and_endpoint():
    serving = ValidatorInfo("vA", 0, 9000.0, "10.0.0.5", 8010)
    assert serving.servable
    assert serving.endpoint() == "http://10.0.0.5:8010"

    not_serving = ValidatorInfo("vB", 1, 9000.0, "0.0.0.0", 0)
    assert not not_serving.servable


def test_ipv6_endpoint_brackets():
    v = ValidatorInfo("vA", 0, 1.0, "2606:4700::1111", 8010)
    assert v.endpoint() == "http://[2606:4700::1111]:8010"


def test_int_ip_is_decoded():
    # bittensor sometimes stores axon ip as an int
    mg = FakeMetagraph(
        hotkeys=["vA"], stake=[5000.0], validator_permit=[True],
        axons=[FakeAxon(ip=int.from_bytes(bytes([1, 2, 3, 4]), "big"), port=8010)],
    )
    [v] = discover_validators(mg)
    assert v.ip == "1.2.3.4" and v.servable


def test_missing_permit_treated_as_permitted():
    # lite metagraph without validator_permit → don't drop everyone
    mg = FakeMetagraph(hotkeys=["vA", "vB"], stake=[1.0, 2.0],
                       validator_permit=None, axons=None)
    vals = discover_validators(mg)
    assert {v.hotkey for v in vals} == {"vA", "vB"}
    assert all(not v.servable for v in vals)  # no axons → not servable


def test_stake_by_hotkey_snapshot():
    vals = [ValidatorInfo("vA", 0, 50.0, "", 0), ValidatorInfo("vB", 1, 30.0, "", 0)]
    assert stake_by_hotkey(vals) == {"vA": 50.0, "vB": 30.0}
