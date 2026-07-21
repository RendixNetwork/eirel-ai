"""Durable signed score archive — the off-chain pre-image for the on-chain commitment.

When a validator finalizes (and commits) its scores for a run, it writes the
canonical SIGNED report — ``{run_id, family_id, validator_hotkey, scores,
timestamp, signature}`` — to a per-run file. This is the durable, tamper-evident
record an external auditor replays: verify the signature, recompute the
commitment hash (commitment.py), and check it equals the validator's on-chain
commitment for the run. Unlike the in-memory ``STORE``, it survives restarts and
persists after the run completes, so the audit answer to "what did validator V
sign for run R?" is always available.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

# run_id reaches us from owner-api; sanitize before using it as a filename so a
# crafted value can't write outside the archive directory.
_SAFE_RUN = re.compile(r"[^A-Za-z0-9._-]")


def _safe_run_id(run_id: str) -> str:
    return _SAFE_RUN.sub("_", str(run_id))[:128]


class ScoreArchive:
    """Per-run signed score reports on disk (one JSON file per run_id)."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self._dir = Path(directory)

    def _path(self, run_id: str) -> Path:
        return self._dir / f"{_safe_run_id(run_id)}.json"

    def write(self, signed_report: dict[str, Any]) -> bool:
        """Atomically persist one signed report (keyed on its run_id). Returns
        False (never raises) on a missing run_id or write error — archiving is
        best-effort and must not break the weight loop."""
        run_id = str((signed_report or {}).get("run_id") or "").strip()
        if not run_id:
            return False
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            path = self._path(run_id)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(signed_report), encoding="utf-8")
            tmp.replace(path)  # atomic swap
            return True
        except OSError:
            return False

    def read(self, run_id: str) -> dict[str, Any] | None:
        """The persisted signed report for a run, or None if not archived."""
        path = self._path(run_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def runs(self) -> list[str]:
        if not self._dir.exists():
            return []
        return sorted(p.stem for p in self._dir.glob("*.json"))


def _default_dir() -> str:
    base = os.getenv("EIREL_SCORE_ARCHIVE_DIR")
    if base:
        return base
    return str(Path(os.getenv("EIREL_DATA_DIR", ".eirel")) / "score-archive")


# Process-local singleton shared by the weight loop (writes) and the
# /v1/consensus/archive endpoint (reads) — same process, same directory.
ARCHIVE = ScoreArchive(_default_dir())
