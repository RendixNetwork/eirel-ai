"""Peer discovery from the metagraph — NOT the owner-api.

Routing discovery through the owner would re-introduce the exact centralization
we're removing (the owner could censor, inject, or partition validators). Every
input here comes from on-chain metagraph state instead:

  * the validator set     → neurons with ``validator_permit`` (and ≥ min stake)
  * the consensus weights → each validator's ``S`` (stake)
  * the gossip endpoints  → each validator's serving ``axon`` (ip / port)

The extraction is a pure, duck-typed function over a synced ``metagraph`` object
so it unit-tests without a chain connection.
"""
from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ValidatorInfo:
    hotkey: str
    uid: int
    stake: float
    ip: str
    port: int

    @property
    def servable(self) -> bool:
        """True when the axon advertises a reachable endpoint we can fetch from."""
        return bool(self.ip) and self.ip not in ("0.0.0.0", "::") and self.port > 0

    def endpoint(self) -> str:
        host = f"[{self.ip}]" if ":" in self.ip else self.ip  # bracket IPv6
        return f"http://{host}:{self.port}"


def _at(seq: Any, idx: int, default: Any) -> Any:
    """Index numpy/torch/list defensively; ``default`` on miss or ``None`` seq."""
    if seq is None:
        return default
    try:
        return seq[idx]
    except (IndexError, KeyError, TypeError):
        return default


def _int_to_ip(value: int) -> str:
    try:
        return str(ipaddress.ip_address(int(value)))
    except (ValueError, TypeError):
        return ""


def _axon_ip_port(axon: Any) -> tuple[str, int]:
    if axon is None:
        return "", 0
    ip = getattr(axon, "ip", "")
    if isinstance(ip, int):
        ip = _int_to_ip(ip)
    try:
        port = int(getattr(axon, "port", 0) or 0)
    except (ValueError, TypeError):
        port = 0
    return str(ip or ""), port


def discover_validators(
    metagraph: Any,
    *,
    min_stake: float = 0.0,
) -> list[ValidatorInfo]:
    """Return every permitted validator with stake ≥ ``min_stake``.

    Includes *this* validator too — the caller separates self (scored locally)
    from peers (fetched). ``validator_permit`` missing (e.g. a lite metagraph in
    a test) is treated as "permitted" so the function degrades gracefully.
    Result is ordered by uid for deterministic iteration.
    """
    hotkeys = list(getattr(metagraph, "hotkeys", []) or [])
    stake = getattr(metagraph, "S", None)
    permits = getattr(metagraph, "validator_permit", None)
    axons = getattr(metagraph, "axons", None)

    out: list[ValidatorInfo] = []
    for uid, raw_hotkey in enumerate(hotkeys):
        hotkey = str(raw_hotkey).strip()
        if not hotkey:
            continue
        if not bool(_at(permits, uid, True)):
            continue
        try:
            stake_val = float(_at(stake, uid, 0.0) or 0.0)
        except (ValueError, TypeError):
            stake_val = 0.0
        if stake_val < min_stake:
            continue
        ip, port = _axon_ip_port(_at(axons, uid, None))
        out.append(ValidatorInfo(hotkey=hotkey, uid=uid, stake=stake_val, ip=ip, port=port))
    return out


def stake_by_hotkey(validators: list[ValidatorInfo]) -> dict[str, float]:
    """Snapshot ``{hotkey: stake}`` — the stake weights every aggregator uses."""
    return {v.hotkey: v.stake for v in validators}
