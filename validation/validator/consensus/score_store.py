"""Validator-local store of this validator's own per-miner scores for a run.

The validator computes per-(task, miner) composites in ``_judge_miner`` and
today POSTs them straight to the owner-api and forgets them — per-run
aggregation lives on the owner. Decentralized consensus needs each validator to
*retain* its own scores so it can (a) gossip them to peers and (b) fold peers'
scores into a stake-weighted median itself. This module is that retained store.

It deliberately mirrors the owner's aggregation formula —
``avg(coalesce(final_task_score, agreement_score))`` over a miner's rows
(see ``_aggregate_miner_from_results``) — so a validator's local ``score_map``
is the same per-miner number the system already trusts, just computed locally
instead of server-side.

Process-local and thread-safe (``record`` may be called from parallel
``asyncio.to_thread`` judge tasks). Optional JSON persistence makes it survive a
mid-run restart; without it a restarted validator simply re-scores or sits out
the round, which the >50%-stake quorum tolerates.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any


def _coalesce_score(result: dict[str, Any]) -> float | None:
    """final_task_score if present, else agreement_score — matching the owner's
    ``coalesce(final_task_score, agreement_score)``. None when neither is set."""
    for key in ("final_task_score", "agreement_score"):
        value = result.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


class ScoreStore:
    """Accumulates ``(run_id, family_id) → {miner_hotkey: [task scores]}`` and
    collapses to one composite per miner on read."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (run_id, family_id) -> miner_hotkey -> list of per-task composites
        self._runs: dict[tuple[str, str], dict[str, list[float]]] = {}

    def record(self, run_id: str, family_id: str, results: list[dict[str, Any]]) -> int:
        """Record one task's per-miner results (the ``miner_results`` list the
        validator already builds). Returns how many scores were captured."""
        if not run_id or not family_id or not results:
            return 0
        captured = 0
        with self._lock:
            family = self._runs.setdefault((run_id, family_id), {})
            for result in results:
                hotkey = str(result.get("miner_hotkey") or "").strip()
                if not hotkey:
                    continue
                score = _coalesce_score(result)
                if score is None:
                    continue
                family.setdefault(hotkey, []).append(score)
                captured += 1
        return captured

    def score_map(self, run_id: str, family_id: str) -> dict[str, float]:
        """``{miner_hotkey: mean composite}`` for the run — this validator's
        opinion, ready to gossip and aggregate."""
        with self._lock:
            family = self._runs.get((run_id, family_id))
            if not family:
                return {}
            return {
                hotkey: sum(scores) / len(scores)
                for hotkey, scores in family.items()
                if scores
            }

    def runs(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._runs.keys())

    def busiest_run(self) -> tuple[str, str] | None:
        """The ``(run_id, family_id)`` this validator has scored the most miners
        for — a stable heuristic for "the run I just finished," which is the one
        to set weights on. ``None`` when nothing has been scored yet."""
        with self._lock:
            if not self._runs:
                return None
            return max(self._runs.items(), key=lambda kv: len(kv[1]))[0]

    def prune(self, keep: set[str]) -> int:
        """Drop runs whose run_id isn't in ``keep`` (bound memory across runs).
        Returns the number of (run, family) entries dropped."""
        with self._lock:
            stale = [key for key in self._runs if key[0] not in keep]
            for key in stale:
                del self._runs[key]
            return len(stale)

    # ── optional durability (survive a mid-run restart) ──────────────────────

    def persist(self, path: str | os.PathLike[str]) -> None:
        with self._lock:
            snapshot = {
                f"{run_id}\t{family_id}": family
                for (run_id, family_id), family in self._runs.items()
            }
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_text(json.dumps(snapshot), encoding="utf-8")
        tmp.replace(path)  # atomic swap

    def load(self, path: str | os.PathLike[str]) -> None:
        p = Path(path)
        if not p.exists():
            return
        try:
            snapshot = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        restored: dict[tuple[str, str], dict[str, list[float]]] = {}
        for key, family in (snapshot or {}).items():
            run_id, _, family_id = str(key).partition("\t")
            if run_id and family_id and isinstance(family, dict):
                restored[(run_id, family_id)] = {
                    str(hk): [float(x) for x in v]
                    for hk, v in family.items()
                    if isinstance(v, list)
                }
        with self._lock:
            self._runs = restored


def store_path() -> str:
    """Disk path for STORE persistence — shared by the eval loop (persist) and
    startup (load) so a restarted validator still serves the scores it gathered.
    """
    explicit = os.getenv("EIREL_SCORE_STORE_PATH")
    if explicit:
        return explicit
    return str(Path(os.getenv("EIREL_DATA_DIR", ".eirel")) / "score-store.json")


# Process-local singleton the eval loop records into and the weight loop reads.
STORE = ScoreStore()
