"""Shadow-mode divergence metrics — the quantitative gate for going decentralized.

In shadow mode a validator computes the stake-weighted-median consensus winner
but still sets the owner's pick on-chain. The question that gates the flip to
``EIREL_WEIGHT_MODE=decentralized`` is: *how often, and how closely, does the
consensus agree with the owner?* A one-off "winner diverged" log line can't
answer that — you need it accumulated across runs.

This module is the pure measurement core:
  * ``top1_agreement`` — did consensus pick the same winner as the owner?
  * ``spearman_rank_correlation`` / ``topk_overlap`` — full-ranking agreement
    when both score maps are available (owner exposes per-miner scores).
  * ``DivergenceTracker`` — accumulates per-run records and reports the running
    agreement rate + mean rank correlation, so an operator can gate on e.g.
    "winner agreement ≥ 0.95 over the last 20 runs" before flipping.

All pure / in-memory; the engine's shadow branch records into a process-global
tracker and logs its summary each cycle.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def top1_agreement(local_winner: str | None, owner_winner: str | None) -> bool:
    """Did consensus and the owner pick the same winner? Two ``None``s (no pick
    either side) count as agreement; one-sided ``None`` is disagreement."""
    return local_winner == owner_winner


def _ranks(score_map: dict[str, float], keys: list[str]) -> list[float]:
    """Average ranks (1 = highest score) for ``keys`` under ``score_map``,
    tie-corrected so equal scores share the mean of their rank positions."""
    ordered = sorted(keys, key=lambda k: score_map[k], reverse=True)
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and score_map[ordered[j + 1]] == score_map[ordered[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # 1-based average rank for the tie group
        for t in range(i, j + 1):
            ranks[ordered[t]] = avg
        i = j + 1
    return [ranks[k] for k in keys]


def spearman_rank_correlation(
    a: dict[str, float], b: dict[str, float]
) -> float | None:
    """Spearman ρ over the miners both maps score. ``None`` when fewer than two
    miners are in common (correlation undefined). ``1.0`` for identical rankings,
    ``-1.0`` for fully reversed."""
    common = sorted(set(a) & set(b))
    n = len(common)
    if n < 2:
        return None
    ra, rb = _ranks(a, common), _ranks(b, common)
    mean_a = sum(ra) / n
    mean_b = sum(rb) / n
    da = [x - mean_a for x in ra]
    db = [x - mean_b for x in rb]
    num = sum(x * y for x, y in zip(da, db))
    den = (sum(x * x for x in da) * sum(y * y for y in db)) ** 0.5
    if den == 0.0:
        # No rank variance on at least one side (e.g. all tied) — treat as
        # perfect agreement, since neither ranking distinguishes anyone.
        return 1.0
    return num / den


def topk_overlap(a: dict[str, float], b: dict[str, float], k: int) -> float:
    """Fraction of the top-``k`` miners shared between the two maps (Jaccard-ish
    over the top-k sets). ``1.0`` = identical top-k, ``0.0`` = disjoint."""
    if k <= 0:
        return 1.0
    top = lambda m: {x for x, _ in sorted(m.items(), key=lambda kv: kv[1], reverse=True)[:k]}
    ta, tb = top(a), top(b)
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(1, len(ta | tb))


@dataclass
class DivergenceRecord:
    run_id: str
    local_winner: str | None
    owner_winner: str | None
    agreed: bool
    rank_correlation: float | None = None


@dataclass
class DivergenceTracker:
    """Accumulates per-run divergence records, keeping the most recent
    ``window`` for a running summary. One record per (run_id) — re-recording a
    run replaces its prior entry, so re-armed continuous-pool runs don't double
    count."""

    window: int = 50
    _records: dict[str, DivergenceRecord] = field(default_factory=dict)
    _order: list[str] = field(default_factory=list)

    def record(
        self,
        *,
        run_id: str,
        local_winner: str | None,
        owner_winner: str | None,
        local_scores: dict[str, float] | None = None,
        owner_scores: dict[str, float] | None = None,
    ) -> DivergenceRecord:
        rank_corr = (
            spearman_rank_correlation(local_scores, owner_scores)
            if local_scores and owner_scores else None
        )
        rec = DivergenceRecord(
            run_id=run_id,
            local_winner=local_winner,
            owner_winner=owner_winner,
            agreed=top1_agreement(local_winner, owner_winner),
            rank_correlation=rank_corr,
        )
        if run_id not in self._records:
            self._order.append(run_id)
        self._records[run_id] = rec
        # Bound memory to the window (drop oldest run ids).
        while len(self._order) > self.window:
            self._records.pop(self._order.pop(0), None)
        return rec

    def n_runs(self) -> int:
        return len(self._records)

    def agreement_rate(self) -> float | None:
        """Fraction of recorded runs where consensus matched the owner winner.
        ``None`` when nothing has been recorded yet."""
        if not self._records:
            return None
        agreed = sum(1 for r in self._records.values() if r.agreed)
        return agreed / len(self._records)

    def mean_rank_correlation(self) -> float | None:
        vals = [r.rank_correlation for r in self._records.values() if r.rank_correlation is not None]
        return sum(vals) / len(vals) if vals else None

    def summary(self) -> str:
        rate = self.agreement_rate()
        rho = self.mean_rank_correlation()
        rate_s = "n/a" if rate is None else f"{rate:.0%}"
        rho_s = "n/a" if rho is None else f"{rho:.3f}"
        return (
            f"divergence over {self.n_runs()} run(s): "
            f"winner_agreement={rate_s} mean_rank_rho={rho_s}"
        )
