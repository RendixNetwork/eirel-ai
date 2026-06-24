"""Signed gossip of per-validator score maps, and verification on receipt.

Each validator serves its own score map signed by its hotkey; peers fetch it,
verify the signature against the *metagraph* hotkey for that axon, and only then
fold it into the stake-weighted median. Two distinct checks must both pass for a
peer's scores to count:

  1. **Authenticity** — the signature is valid for the claimed ``validator_hotkey``
     over the report's canonical bytes (``verify_report``).
  2. **Identity binding** — that claimed hotkey equals the metagraph hotkey of the
     axon we fetched from (``fetch_peer``), so a node can't serve scores under
     another validator's name.

The signed canonical message also pins ``run_id``/``family_id``, so a report
can't be replayed across runs. **Equivocation** — serving different scores to
different peers within a run — is caught by an optional third check
(``require_commitment``): the report's scores must hash to the peer's on-chain
commitment for this run (commitment.py). A validator can match at most one
on-chain commitment per run, so a second, conflicting score map is rejected.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from validation.validator.consensus.aggregate import ValidatorReport
from validation.validator.consensus.commitment import verify_scores_against_commitment
from validation.validator.consensus.discovery import ValidatorInfo

_SCORES_PATH = "/v1/consensus/scores"


def consensus_scores_path(run_id: str) -> str:
    return f"{_SCORES_PATH}/{run_id}"


def _canonical_message(
    run_id: str, family_id: str, hotkey: str, scores: dict[str, float], timestamp: str
) -> bytes:
    """Deterministic bytes both signer and verifier agree on. Scores are keyed
    in sorted order; ``json.dumps`` round-trips Python floats exactly, so the
    receiver re-derives identical bytes from the parsed report."""
    body = {
        "run_id": str(run_id),
        "family_id": str(family_id),
        "validator_hotkey": str(hotkey),
        "timestamp": str(timestamp),
        "scores": {k: scores[k] for k in sorted(scores)},
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_scores(
    keypair: Any,
    *,
    run_id: str,
    family_id: str,
    scores: dict[str, float],
    timestamp: str,
) -> dict[str, Any]:
    """Build this validator's signed score report (the wire payload)."""
    clean = {str(k): float(v) for k, v in scores.items()}
    msg = _canonical_message(run_id, family_id, keypair.ss58_address, clean, timestamp)
    signature = keypair.sign(msg)
    return {
        "run_id": str(run_id),
        "family_id": str(family_id),
        "validator_hotkey": keypair.ss58_address,
        "timestamp": str(timestamp),
        "scores": clean,
        "signature": "0x" + signature.hex(),
    }


def verify_report(report: dict[str, Any]) -> bool:
    """True iff the signature is valid for ``report['validator_hotkey']`` over
    the report's canonical content. Does *not* assert the hotkey is an authorized
    validator — the caller cross-checks that against the metagraph."""
    try:
        hotkey = str(report["validator_hotkey"])
        sig_hex = str(report["signature"])
        signature = bytes.fromhex(sig_hex[2:] if sig_hex.startswith("0x") else sig_hex)
        scores = {str(k): float(v) for k, v in (report.get("scores") or {}).items()}
        msg = _canonical_message(
            report["run_id"], report["family_id"], hotkey, scores, report["timestamp"]
        )
    except (KeyError, ValueError, TypeError):
        return False
    import bittensor as bt  # lazy — keeps importing this module cheap for tests

    try:
        return bool(bt.Keypair(ss58_address=hotkey).verify(msg, signature))
    except Exception:  # noqa: BLE001 — malformed key/sig → reject
        return False


def report_to_validator_report(report: dict[str, Any], *, stake: float) -> ValidatorReport:
    scores = {str(k): float(v) for k, v in (report.get("scores") or {}).items()}
    return ValidatorReport(
        hotkey=str(report["validator_hotkey"]), stake=float(stake), scores=scores
    )


async def fetch_peer(
    client: Any,
    vinfo: ValidatorInfo,
    *,
    run_id: str,
    family_id: str,
    timeout: float = 8.0,
    committed_payload: str | None = None,
    require_commitment: bool = False,
) -> ValidatorReport | None:
    """Fetch + fully validate one peer's report. Any failure returns ``None`` so
    the peer is silently dropped from the round (liveness handled by quorum).

    When ``require_commitment`` is set, the report's scores must also hash to the
    peer's on-chain ``committed_payload`` for this run (anti-equivocation) — a
    mismatch or missing commitment drops the peer."""
    if not vinfo.servable:
        return None
    url = vinfo.endpoint() + consensus_scores_path(run_id)
    try:
        resp = await client.get(url, timeout=timeout)
        if getattr(resp, "status_code", None) != 200:
            return None
        report = resp.json()
    except Exception:  # noqa: BLE001 — unreachable / malformed peer → drop
        return None
    if not isinstance(report, dict):
        return None
    # Identity binding: served hotkey must be THIS axon's metagraph hotkey.
    if str(report.get("validator_hotkey")) != vinfo.hotkey:
        return None
    if str(report.get("run_id")) != str(run_id) or str(report.get("family_id")) != str(family_id):
        return None
    if not verify_report(report):
        return None
    if require_commitment:
        scores = {str(k): float(v) for k, v in (report.get("scores") or {}).items()}
        if not verify_scores_against_commitment(
            run_id=run_id, family_id=family_id, scores=scores, committed_payload=committed_payload,
        ):
            return None  # equivocated / uncommitted scores → drop
    return report_to_validator_report(report, stake=vinfo.stake)


async def collect_reports(
    *,
    client: Any,
    validators: list[ValidatorInfo],
    self_hotkey: str,
    self_scores: dict[str, float],
    run_id: str,
    family_id: str,
    per_peer_timeout: float = 8.0,
    commitments: dict[str, str] | None = None,
    require_commitment: bool = False,
) -> list[ValidatorReport]:
    """This validator's own report (from local scores, no network) + every
    peer's verified report. Stake for each comes from the metagraph snapshot in
    ``validators`` — so a peer can report scores but not its own weight.

    ``commitments`` maps hotkey → on-chain committed payload; with
    ``require_commitment`` it enforces that each peer's scores match its
    commitment (anti-equivocation). Self is never commitment-checked."""
    stake_of = {v.hotkey: v.stake for v in validators}
    commitments = commitments or {}
    reports: list[ValidatorReport] = []

    if self_scores:
        reports.append(
            ValidatorReport(
                hotkey=self_hotkey,
                stake=float(stake_of.get(self_hotkey, 0.0)),
                scores=dict(self_scores),
            )
        )

    peers = [v for v in validators if v.hotkey != self_hotkey and v.servable]
    if peers:
        fetched = await asyncio.gather(
            *(
                fetch_peer(
                    client, v, run_id=run_id, family_id=family_id, timeout=per_peer_timeout,
                    committed_payload=commitments.get(v.hotkey),
                    require_commitment=require_commitment,
                )
                for v in peers
            ),
            return_exceptions=True,
        )
        reports.extend(r for r in fetched if isinstance(r, ValidatorReport))
    return reports
