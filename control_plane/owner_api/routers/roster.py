"""Decentralized-execution distribution endpoints (Phase 0).

Two read-only routes the owner serves so validators can run miner submissions
on their own infrastructure without trusting the owner for response/latency/cost
(only for *who competes* and *what code*, both cryptographically committed):

    GET /v1/runs/{run_id}/roster?family_id=...                  (validator hotkey)
        The owner-signed roster for a frozen run/family snapshot: each member's
        hotkey + submission_id + archive_sha256, plus the task-bundle ref.
        Validators verify the owner signature and pin the committed hashes.

    GET /v1/runs/{run_id}/submissions/{submission_id}/archive   (validator hotkey)
        The raw submission archive bytes. The validator hashes them and refuses
        to run unless the hash matches the roster's committed archive_sha256.

Both are purely additive — they read existing tables (EpochTargetSnapshot,
ManagedMinerSubmission, SubmissionArtifact) and do not touch the live
claim/evaluate/aggregate path. Auth is the same registered-active-validator
signature gate used by the tool-call ledger.

Note: serving archive bytes to validators is intentional — in decentralized
execution every validator runs the code, so submission code is no longer
owner-confidential.
"""
from __future__ import annotations

import logging
import os
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import select
from starlette.responses import Response

from control_plane.owner_api.dependencies import validator_dependency
from control_plane.owner_api.managed import ManagedOwnerServices
from shared.common.bittensor_signing import LoadedSigner, load_signer
from shared.common.models import (
    EpochTargetSnapshot,
    ManagedMinerSubmission,
    SubmissionArtifact,
)
from shared.common.roster import build_roster, sign_roster

logger = logging.getLogger(__name__)

router = APIRouter(tags=["roster"])

_OWNER_SIGNER: LoadedSigner | None = None


def _owner_signer(settings) -> LoadedSigner:
    """Cached owner signer. Prefers ``EIREL_OWNER_MNEMONIC``; falls back to the
    owner wallet files already used to resolve ``owner_hotkey_ss58``. 503 when
    no signing key is available (the owner can't sign rosters without it)."""
    global _OWNER_SIGNER
    if _OWNER_SIGNER is None:
        try:
            _OWNER_SIGNER = load_signer(
                mnemonic=os.getenv("EIREL_OWNER_MNEMONIC") or None,
                wallet_name=getattr(settings, "owner_wallet_name", None) or None,
                hotkey_name=getattr(settings, "owner_hotkey_name", None) or None,
                wallet_path=getattr(settings, "owner_wallet_path", None) or None,
            )
        except Exception as exc:  # noqa: BLE001 — surface as a clean 503
            raise HTTPException(
                status_code=503,
                detail=(
                    "owner signing key not configured "
                    "(set EIREL_OWNER_MNEMONIC or the owner wallet)"
                ),
            ) from exc
    return _OWNER_SIGNER


def _reset_owner_signer() -> None:
    """Test hook — drop the cached signer so a test can install its own key."""
    global _OWNER_SIGNER
    _OWNER_SIGNER = None


def _task_bundle_ref(run_id: str, family_id: str) -> str:
    template = os.getenv(
        "EIREL_EVAL_POOL_KEY_TEMPLATE", "{family_id}/pool-run-{run_id}.json"
    )
    return template.format(family_id=family_id, run_id=run_id)


def _member_integrity(session, snapshot: EpochTargetSnapshot) -> list[dict]:
    """Map the snapshot's frozen members to integrity records, joining each
    member's submission_id to its committed ``archive_sha256``. Members whose
    submission row is missing are skipped (they can't be run anyway)."""
    members: list[dict] = []
    for member in (snapshot.members_json or []):
        meta = (member or {}).get("metadata") or {}
        submission_id = meta.get("submission_id")
        if not submission_id:
            continue
        submission = session.get(ManagedMinerSubmission, submission_id)
        if submission is None:
            continue
        members.append(
            {
                "hotkey": member.get("hotkey") or submission.miner_hotkey,
                "submission_id": submission_id,
                "deployment_id": meta.get("deployment_id") or "",
                "archive_sha256": submission.archive_sha256,
                # The miner's parsed manifest (entry module, runtime port,
                # resources) — carried under the owner signature so a local-exec
                # validator can build the pod without a separate unsigned fetch.
                "manifest_json": submission.manifest_json or {},
            }
        )
    return members


@router.get("/v1/runs/{run_id}/roster")
async def get_run_roster(
    request: Request,
    run_id: str,
    family_id: str = Query(min_length=1, max_length=64),
    validator_hotkey: str = Depends(validator_dependency),
) -> dict:
    del validator_hotkey  # auth-only — registered active validators may read
    services: ManagedOwnerServices = request.app.state.services
    signer = _owner_signer(services.settings)
    with services.db.sessionmaker() as session:
        snapshot = session.execute(
            select(EpochTargetSnapshot).where(
                EpochTargetSnapshot.run_id == run_id,
                EpochTargetSnapshot.family_id == family_id,
            )
        ).scalar_one_or_none()
        if snapshot is None:
            raise HTTPException(
                status_code=404,
                detail="no frozen snapshot for this run/family yet",
            )
        members = _member_integrity(session, snapshot)
        roster = build_roster(
            run_id=run_id,
            family_id=family_id,
            benchmark_version=snapshot.benchmark_version,
            rubric_version=snapshot.rubric_version,
            judge_model=snapshot.judge_model,
            task_bundle_ref=_task_bundle_ref(run_id, family_id),
            members=members,
            timestamp=datetime.now(UTC).isoformat(),
        )
    return sign_roster(signer.keypair, roster)


@router.get("/v1/runs/{run_id}/submissions/{submission_id}/archive")
async def get_submission_archive(
    request: Request,
    run_id: str,
    submission_id: str,
    validator_hotkey: str = Depends(validator_dependency),
) -> Response:
    del run_id, validator_hotkey  # auth-only; submission_id is the key
    services: ManagedOwnerServices = request.app.state.services
    with services.db.sessionmaker() as session:
        submission = session.get(ManagedMinerSubmission, submission_id)
        if submission is None:
            raise HTTPException(status_code=404, detail="submission not found")
        artifact = session.get(SubmissionArtifact, submission.artifact_id)
        if artifact is None:
            raise HTTPException(status_code=404, detail="submission artifact not found")
        data = bytes(artifact.archive_bytes)
        archive_sha256 = submission.archive_sha256
    return Response(
        content=data,
        media_type="application/gzip",
        headers={
            "X-Archive-Sha256": archive_sha256,
            "Content-Disposition": f'attachment; filename="{submission_id}.tar.gz"',
        },
    )
