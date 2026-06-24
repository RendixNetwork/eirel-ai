"""Owner-signed run roster — the anti-equivocation backbone for decentralized
execution.

When validators run miner submissions on their *own* infrastructure (instead of
through the owner's HTTP proxy), they must agree on exactly two things the owner
still controls: *which* submissions compete in a run, and *what code* each one
is. A malicious owner could otherwise hand validator A submission X and
validator B a tampered X'. The roster closes that: the owner serves a single
document — per run/family, listing each member's ``archive_sha256`` — signed by
the owner hotkey. Every validator fetches it, verifies the signature against the
*known* owner hotkey, and refuses to run any archive whose bytes don't hash to
the committed value. The owner cannot show two validators different rosters
without producing two conflicting signed statements.

This module is the pure sign/verify core, imported by BOTH sides: owner-api
signs (``sign_roster``); the validator verifies (``verify_roster``) and looks up
the committed hash before executing (``archive_hash_for``). Signing/verification
use the same ``bittensor.Keypair`` primitives as the score-gossip layer.
"""
from __future__ import annotations

import json
from typing import Any


def canonical_roster_bytes(roster: dict[str, Any]) -> bytes:
    """Deterministic serialization of the roster body that gets signed.

    Sorted keys + compact separators so the exact same bytes are produced on
    the signing side and every verifying side regardless of dict ordering.
    """
    return json.dumps(
        roster, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def build_roster(
    *,
    run_id: str,
    family_id: str,
    benchmark_version: str | None,
    rubric_version: str | None,
    judge_model: str | None,
    task_bundle_ref: str,
    members: list[dict[str, Any]],
    timestamp: str,
) -> dict[str, Any]:
    """Assemble the canonical roster body.

    ``members`` is normalized to exactly ``{hotkey, submission_id,
    deployment_id, archive_sha256, manifest_json}`` per entry and **sorted** (by
    hotkey then submission_id) so the signed bytes don't depend on DB row order.

    ``manifest_json`` rides inside the signed body so the validator can build the
    pod (entry module, runtime port, resources) from tamper-evident config — the
    owner can't hand one validator a different manifest than another.
    """
    norm = sorted(
        (
            {
                "hotkey": str(m["hotkey"]),
                "submission_id": str(m["submission_id"]),
                "deployment_id": str(m.get("deployment_id") or ""),
                "archive_sha256": str(m["archive_sha256"]),
                "manifest_json": m.get("manifest_json") or {},
            }
            for m in members
        ),
        key=lambda m: (m["hotkey"], m["submission_id"]),
    )
    return {
        "run_id": str(run_id),
        "family_id": str(family_id),
        "benchmark_version": str(benchmark_version or ""),
        "rubric_version": str(rubric_version or ""),
        "judge_model": str(judge_model or ""),
        "task_bundle_ref": str(task_bundle_ref or ""),
        "members": norm,
        "timestamp": str(timestamp),
    }


def sign_roster(keypair: Any, roster: dict[str, Any]) -> dict[str, Any]:
    """Wrap ``roster`` with the owner hotkey + a signature over its canonical
    bytes. The returned envelope is what the roster endpoint serves."""
    signature = keypair.sign(canonical_roster_bytes(roster))
    return {
        "roster": roster,
        "owner_hotkey": keypair.ss58_address,
        "signature": "0x" + signature.hex(),
    }


def verify_roster(
    signed: dict[str, Any], *, expected_owner_hotkey: str | None = None
) -> bool:
    """True iff the signature is valid for ``owner_hotkey`` over the roster body.

    When ``expected_owner_hotkey`` is given (the validator's pinned owner
    identity), the served hotkey must equal it — otherwise an attacker could
    serve a roster validly signed by *some other* key. ``bittensor`` is imported
    lazily so this module stays importable in pure-logic test contexts.
    """
    try:
        roster = signed["roster"]
        owner_hotkey = str(signed["owner_hotkey"])
        sig_hex = str(signed["signature"])
    except (KeyError, TypeError):
        return False
    if not isinstance(roster, dict):
        return False
    if expected_owner_hotkey is not None and owner_hotkey != str(expected_owner_hotkey):
        return False
    if sig_hex.startswith("0x"):
        sig_hex = sig_hex[2:]
    try:
        signature = bytes.fromhex(sig_hex)
    except ValueError:
        return False
    try:
        import bittensor as bt

        keypair = bt.Keypair(ss58_address=owner_hotkey)
        return bool(keypair.verify(canonical_roster_bytes(roster), signature))
    except Exception:
        return False


def archive_hash_for(signed: dict[str, Any], submission_id: str) -> str | None:
    """The committed ``archive_sha256`` for a submission in a (verified) roster,
    or ``None`` if it isn't a member. Call ``verify_roster`` first."""
    roster = signed.get("roster") if isinstance(signed, dict) else None
    members = (roster or {}).get("members") or []
    for member in members:
        if str(member.get("submission_id")) == str(submission_id):
            return str(member.get("archive_sha256"))
    return None
