"""On-chain score-hash commitment — makes validator equivocation provable.

A validator commits ``H(run_id, family_id, its score map)`` on-chain (the
Bittensor commitments pallet) for the run it scored. A peer that fetches that
validator's gossiped scores recomputes the hash and checks it against the
on-chain commitment: a validator that serves two *different* score maps for one
run can match at most one on-chain commitment, so the other is provably
equivocated and is dropped. The commit extrinsic also lands in block history,
giving an external auditor a tamper-evident record of what each validator
committed per run.

This module is the pure hash/payload/verify core (unit-testable) plus thin,
duck-typed wrappers over ``subtensor.commit`` / ``subtensor.get_all_commitments``
(so callers can inject a fake). The hash is computed over the SAME score
representation gossip signs, and is timestamp-free so it's reproducible from the
served scores regardless of when they were fetched.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

# Versioned prefix so a reader can tell an EIREL score commitment from any other
# use of the hotkey's single commitment slot, and migrate the format later.
COMMITMENT_PREFIX = "eirel/scores/v1"


def _canonical(run_id: str, family_id: str, scores: dict[str, float]) -> bytes:
    clean = {str(k): float(v) for k, v in scores.items()}
    body = {
        "run_id": str(run_id),
        "family_id": str(family_id),
        "scores": {k: clean[k] for k in sorted(clean)},
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def score_commitment_hash(*, run_id: str, family_id: str, scores: dict[str, float]) -> str:
    """Deterministic hex sha256 over (run_id, family_id, sorted scores). Both the
    committer (its STORE score map) and a verifier (the received report's scores)
    produce the same digest when the validator is honest."""
    return hashlib.sha256(_canonical(run_id, family_id, scores)).hexdigest()


def build_commitment_payload(*, run_id: str, family_id: str, scores: dict[str, float]) -> str:
    """The on-chain string: ``eirel/scores/v1:<run_id>:<sha256hex>`` (~87 bytes,
    well within the commitment field limit)."""
    digest = score_commitment_hash(run_id=run_id, family_id=family_id, scores=scores)
    return f"{COMMITMENT_PREFIX}:{run_id}:{digest}"


def parse_commitment_payload(payload: str | None) -> tuple[str, str] | None:
    """``(run_id, sha256hex)`` from a committed payload, or ``None`` if it isn't a
    well-formed EIREL score commitment."""
    if not payload or not str(payload).startswith(COMMITMENT_PREFIX + ":"):
        return None
    rest = str(payload)[len(COMMITMENT_PREFIX) + 1:]
    run_id, sep, digest = rest.rpartition(":")
    if not sep or len(digest) != 64 or not run_id:
        return None
    return run_id, digest


def verify_scores_against_commitment(
    *, run_id: str, family_id: str, scores: dict[str, float], committed_payload: str | None
) -> bool:
    """True iff ``scores`` hash to the committed digest for this run. False on a
    missing/malformed commitment, a wrong-run commitment, or a hash mismatch
    (equivocation / uncommitted scores)."""
    parsed = parse_commitment_payload(committed_payload)
    if parsed is None:
        return False
    committed_run, committed_hash = parsed
    if committed_run != str(run_id):
        return False
    return score_commitment_hash(run_id=run_id, family_id=family_id, scores=scores) == committed_hash


# ── thin chain wrappers (duck-typed subtensor; raise on failure, caller wraps) ─

def commit_score_hash(
    subtensor: Any, wallet: Any, *, netuid: int, run_id: str, family_id: str, scores: dict[str, float]
) -> bool:
    """Publish this validator's score-hash commitment on-chain for ``run_id``."""
    payload = build_commitment_payload(run_id=run_id, family_id=family_id, scores=scores)
    return bool(subtensor.commit(wallet=wallet, netuid=int(netuid), data=payload))


def fetch_all_commitments(subtensor: Any, *, netuid: int) -> dict[str, str]:
    """``{hotkey: committed_payload}`` for the subnet — one chain call, used to
    verify every peer's gossiped scores against its commitment."""
    result = subtensor.get_all_commitments(int(netuid))
    return {str(k): str(v) for k, v in (result or {}).items()}
