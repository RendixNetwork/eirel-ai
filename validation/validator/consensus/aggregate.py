"""Deterministic consensus aggregation — stake-weighted median + winner-take-all.

This is the consensus-critical core of decentralized weight-setting. Every
honest validator runs these *pure* functions over the same gossiped inputs (the
per-validator score maps + the metagraph stake snapshot at the epoch block) and
must arrive at the *identical* winner — that identity is what makes the on-chain
Yuma vote unanimous instead of a copied owner pick.

Design invariants (do not break — they are what convergence rests on):
  * Pure & deterministic: no clocks, no randomness, no network. Same inputs →
    same output, byte-for-byte, on every validator.
  * Stake-weighted MEDIAN, never mean: the winner is correct as long as >50% of
    the participating stake is honest, regardless of who the dishonest minority
    is. A mean would let one high-stake liar drag the result.
  * Total order on ties: rank by (score desc, hotkey asc) so two validators with
    identical scores never pick different winners.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ValidatorReport:
    """One validator's gossiped, signature-verified scores for the run.

    ``stake`` is that validator's stake from the epoch-block metagraph snapshot
    (the same snapshot on every aggregator). ``scores`` maps miner hotkey →
    composite in [0, 1]; a miner absent from the map simply wasn't scored by
    this validator and contributes nothing to that miner's median.
    """

    hotkey: str
    stake: float
    scores: dict[str, float]


def stake_weighted_median(samples: list[tuple[float, float]]) -> float | None:
    """Return the score at which cumulative stake first reaches half of total.

    ``samples`` is a list of ``(score, stake)``. Zero/negative-stake samples are
    dropped. Returns ``None`` when no positive-stake sample exists.

    Lower-median convention: with an even split we take the lower of the two
    central values, which is deterministic and conservative (a challenger needs
    genuine majority support, not a knife-edge, to move the median up).
    """
    pairs = sorted(((s, w) for s, w in samples if w > 0.0), key=lambda p: p[0])
    if not pairs:
        return None
    half = sum(w for _, w in pairs) / 2.0
    cumulative = 0.0
    for score, weight in pairs:
        cumulative += weight
        # ``>=`` with the sorted-ascending walk yields the lower median on an
        # exact even split — deterministic across validators.
        if cumulative >= half:
            return score
    return pairs[-1][0]  # unreachable (cumulative reaches the full total)


def aggregate_scores(reports: list[ValidatorReport]) -> dict[str, float]:
    """Per-miner stake-weighted median across all validator reports.

    The miner set is the union over every report. For each miner, only the
    validators that actually scored it (and have positive stake) contribute to
    its median — so a miner scored by few validators is judged by those few,
    weighted by their stake.
    """
    miners: set[str] = set()
    for report in reports:
        miners.update(report.scores.keys())

    consensus: dict[str, float] = {}
    for miner in sorted(miners):  # sorted → deterministic iteration
        samples = [
            (report.scores[miner], report.stake)
            for report in reports
            if miner in report.scores and report.stake > 0.0
        ]
        median = stake_weighted_median(samples)
        if median is not None:
            consensus[miner] = median
    return consensus


def participating_stake(reports: list[ValidatorReport]) -> float:
    """Total positive stake represented by the gathered reports (for quorum)."""
    return sum(r.stake for r in reports if r.stake > 0.0)


def select_winner(
    consensus: dict[str, float],
    *,
    incumbent: str | None,
    margin: float,
) -> str | None:
    """Winner-take-all with a dethrone-by-``margin`` hysteresis.

    The incumbent (the miner currently holding the on-chain weight) keeps the
    crown unless a challenger's consensus score beats the incumbent's by at
    least ``margin``. The margin must exceed typical inter-validator score
    variance, or near-ties flap the winner; the hysteresis is what makes
    winner-take-all stable under decentralized scoring.

    Returns ``None`` only when ``consensus`` is empty.
    """
    if not consensus:
        return None

    # Total order: highest score first, hotkey as the deterministic tie-break.
    top_hotkey, top_score = sorted(consensus.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    if incumbent is None or incumbent not in consensus:
        return top_hotkey  # no defensible incumbent → the ranked top wins
    if top_hotkey == incumbent:
        return incumbent  # incumbent already on top
    # A challenger unseats the incumbent only by clearing the margin.
    if top_score >= consensus[incumbent] + margin:
        return top_hotkey
    return incumbent


def winner_weight_vector(
    winner: str | None,
    miner_hotkeys: list[str],
    *,
    family_weight: float = 1.0,
) -> dict[str, float]:
    """Winner-take-all vector: ``{winner: family_weight}``. Empty when there is
    no winner (caller burns the unallocated remainder to UID 0)."""
    if winner is None or winner not in set(miner_hotkeys):
        return {}
    return {winner: family_weight}
