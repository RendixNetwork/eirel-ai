"""Consensus orchestration: metagraph + local scores + peer gossip → winner.

This is what the weight-setting loop calls instead of ``GET /v1/weights``. It
ties the pure pieces together and returns a ``weights_by_hotkey`` map in the
*same shape* the owner endpoint returned — so the loop's downstream (uid
resolution, burn-to-UID-0, ``set_weights``, on-chain verify) is reused unchanged.

The single network step is the peer gossip; everything else is deterministic
over the epoch-block metagraph snapshot, so honest validators that gathered the
same reports land on the same winner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from validation.validator.consensus.aggregate import (
    aggregate_scores,
    participating_stake,
    select_winner,
)
from validation.validator.consensus.discovery import discover_validators
from validation.validator.consensus.gossip import collect_reports


@dataclass(slots=True)
class ConsensusResult:
    run_id: str
    family_id: str
    winner: str | None
    incumbent: str | None
    weights_by_hotkey: dict[str, float]
    consensus_scores: dict[str, float] = field(default_factory=dict)
    n_reports: int = 0
    participating_stake: float = 0.0
    total_stake: float = 0.0
    quorum_met: bool = False

    def summary(self) -> str:
        return (
            f"run={self.run_id} winner={self.winner} incumbent={self.incumbent} "
            f"reports={self.n_reports} stake={self.participating_stake:.0f}/"
            f"{self.total_stake:.0f} quorum={'yes' if self.quorum_met else 'NO'}"
        )


def current_incumbent(metagraph: Any) -> str | None:
    """The miner currently holding the crown = the highest-incentive neuron.

    Incentive (``metagraph.I``) is what a *miner* earns from consensus weight, so
    its argmax is the current winner — a single on-chain fact every validator
    reads identically, which is what the dethrone-margin hysteresis needs.
    """
    hotkeys = list(getattr(metagraph, "hotkeys", []) or [])
    incentive = getattr(metagraph, "I", None)
    if incentive is None or not hotkeys:
        return None
    best_uid, best_val = None, 0.0
    for uid in range(len(hotkeys)):
        try:
            val = float(incentive[uid])
        except (IndexError, TypeError, ValueError):
            continue
        if val > best_val:
            best_val, best_uid = val, uid
    return str(hotkeys[best_uid]) if best_uid is not None else None


async def compute_consensus(
    *,
    metagraph: Any,
    http_client: Any,
    self_hotkey: str,
    run_id: str,
    family_id: str,
    local_scores: dict[str, float],
    min_stake: float = 0.0,
    margin: float = 0.05,
    quorum_fraction: float = 0.5,
    per_peer_timeout: float = 8.0,
    commitments: dict[str, str] | None = None,
    require_commitment: bool = False,
) -> ConsensusResult:
    """Gather verified validator reports, stake-weighted-median them, and pick the
    winner under the dethrone margin. Returns ``weights_by_hotkey={winner: 1.0}``
    when quorum is met, else an empty map (caller holds / burns).

    ``commitments`` (hotkey → on-chain committed payload) with
    ``require_commitment`` rejects peers whose gossiped scores don't match their
    on-chain commitment for this run (anti-equivocation)."""
    validators = discover_validators(metagraph, min_stake=min_stake)
    total_stake = sum(v.stake for v in validators)

    reports = await collect_reports(
        client=http_client,
        validators=validators,
        self_hotkey=self_hotkey,
        self_scores=local_scores,
        run_id=run_id,
        family_id=family_id,
        per_peer_timeout=per_peer_timeout,
        commitments=commitments,
        require_commitment=require_commitment,
    )
    part = participating_stake(reports)
    quorum_met = total_stake > 0.0 and part >= quorum_fraction * total_stake

    incumbent = current_incumbent(metagraph)
    consensus = aggregate_scores(reports)

    winner = select_winner(consensus, incumbent=incumbent, margin=margin) if quorum_met else None
    weights = {winner: 1.0} if winner else {}

    return ConsensusResult(
        run_id=run_id,
        family_id=family_id,
        winner=winner,
        incumbent=incumbent,
        weights_by_hotkey=weights,
        consensus_scores=consensus,
        n_reports=len(reports),
        participating_stake=part,
        total_stake=total_stake,
        quorum_met=quorum_met,
    )
