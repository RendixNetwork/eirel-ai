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

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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

    def ordered_records(self) -> list[DivergenceRecord]:
        return [self._records[rid] for rid in self._order if rid in self._records]

    # ── durability: survive restarts so the gate window is a real history ─────

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "order": list(self._order),
            "records": {
                rid: {
                    "run_id": r.run_id, "local_winner": r.local_winner,
                    "owner_winner": r.owner_winner, "agreed": r.agreed,
                    "rank_correlation": r.rank_correlation,
                }
                for rid, r in self._records.items()
            },
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        self.window = int(data.get("window", self.window))
        self._records = {
            str(rid): DivergenceRecord(
                run_id=str(r.get("run_id") or rid),
                local_winner=r.get("local_winner"),
                owner_winner=r.get("owner_winner"),
                agreed=bool(r.get("agreed")),
                rank_correlation=r.get("rank_correlation"),
            )
            for rid, r in (data.get("records") or {}).items()
        }
        order = data.get("order") or list(self._records.keys())
        self._order = [str(x) for x in order if str(x) in self._records]

    def persist(self, path: str | os.PathLike[str]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        tmp.replace(path)  # atomic swap

    def load(self, path: str | os.PathLike[str]) -> None:
        p = Path(path)
        if not p.exists():
            return
        try:
            self.load_dict(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            return


def divergence_path() -> str:
    explicit = os.getenv("EIREL_DIVERGENCE_PATH")
    if explicit:
        return explicit
    return str(Path(os.getenv("EIREL_DATA_DIR", ".eirel")) / "shadow-divergence.json")


def _signing_bytes(body: dict[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def divergence_summary_body(
    tracker: DivergenceTracker, *, validator_hotkey: str, weight_mode: str, timestamp: str
) -> dict[str, Any]:
    """The summary payload that gets signed — running stats + the per-run records
    behind them, so a verifier can both check the signature and recompute the
    aggregate from the records."""
    return {
        "validator_hotkey": str(validator_hotkey),
        "weight_mode": str(weight_mode),
        "window": tracker.window,
        "n_runs": tracker.n_runs(),
        "winner_agreement": tracker.agreement_rate(),
        "mean_rank_rho": tracker.mean_rank_correlation(),
        "records": [
            {
                "run_id": r.run_id, "local_winner": r.local_winner,
                "owner_winner": r.owner_winner, "agreed": r.agreed,
                "rank_correlation": r.rank_correlation,
            }
            for r in tracker.ordered_records()
        ],
        "timestamp": str(timestamp),
    }


def sign_divergence(
    keypair: Any, tracker: DivergenceTracker, *, weight_mode: str, timestamp: str
) -> dict[str, Any]:
    """Hotkey-signed divergence summary — the tamper-evident gate evidence a peer
    or auditor fetches to confirm a validator's shadow-mode agreement before the
    network flips to decentralized."""
    body = divergence_summary_body(
        tracker, validator_hotkey=keypair.ss58_address, weight_mode=weight_mode, timestamp=timestamp,
    )
    signature = keypair.sign(_signing_bytes(body))
    return {"summary": body, "validator_hotkey": keypair.ss58_address, "signature": "0x" + signature.hex()}


def verify_divergence(signed: dict[str, Any], *, expected_hotkey: str | None = None) -> bool:
    """True iff the signature is valid for ``validator_hotkey`` over the summary.
    Lazy ``bittensor`` import keeps this module cheap to import in tests."""
    try:
        body = signed["summary"]
        hotkey = str(signed["validator_hotkey"])
        sig_hex = str(signed["signature"])
    except (KeyError, TypeError):
        return False
    if not isinstance(body, dict) or body.get("validator_hotkey") != hotkey:
        return False
    if expected_hotkey is not None and hotkey != str(expected_hotkey):
        return False
    try:
        signature = bytes.fromhex(sig_hex[2:] if sig_hex.startswith("0x") else sig_hex)
    except ValueError:
        return False
    try:
        import bittensor as bt

        return bool(bt.Keypair(ss58_address=hotkey).verify(_signing_bytes(body), signature))
    except Exception:  # noqa: BLE001
        return False


# Process-local singleton: the weight loop records + persists into it, the
# /v1/consensus/divergence endpoint signs + serves it.
TRACKER = DivergenceTracker(window=int(os.getenv("EIREL_SHADOW_DIVERGENCE_WINDOW", "50")))
