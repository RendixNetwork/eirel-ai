"""Tests for the decentralized-execution distribution endpoints:

  * GET /v1/runs/{run_id}/roster                              (owner-signed)
  * GET /v1/runs/{run_id}/submissions/{submission_id}/archive (raw bytes)

Handler-level (no TestClient): a real SQLite DB is seeded with a snapshot +
submission + artifact, and the route functions are called directly with the
auth dependency injected — matching tests/owner_api/test_eval_job_ledger_endpoint.py.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import bittensor as bt
import pytest

from shared.common.database import Database
from shared.common.models import (
    EpochTargetSnapshot,
    ManagedMinerSubmission,
    SubmissionArtifact,
)
from shared.common.roster import verify_roster, archive_hash_for
from control_plane.owner_api.routers import roster as roster_router
from control_plane.owner_api.routers.roster import (
    get_run_roster,
    get_submission_archive,
)


_ARCHIVE = b"\x1f\x8b\x08 fake-gzip-archive-bytes"
_SHA = hashlib.sha256(_ARCHIVE).hexdigest()


@pytest.fixture()
def owner_kp(monkeypatch):
    mnemonic = bt.Keypair.generate_mnemonic()
    kp = bt.Keypair.create_from_mnemonic(mnemonic)
    monkeypatch.setenv("EIREL_OWNER_MNEMONIC", mnemonic)
    roster_router._reset_owner_signer()
    yield kp
    roster_router._reset_owner_signer()


def _seed(tmp_path) -> Database:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'roster.db'}")
    db.create_all()
    with db.sessionmaker() as session:
        session.add(SubmissionArtifact(
            id="art-1", archive_bytes=_ARCHIVE, sha256=_SHA,
            size_bytes=len(_ARCHIVE), manifest_json={"entry": "app:app"},
        ))
        session.add(ManagedMinerSubmission(
            id="sub-1", miner_hotkey="5Hminer", submission_seq=1,
            family_id="general_chat", status="received", artifact_id="art-1",
            manifest_json={"entry": "app:app"}, archive_sha256=_SHA,
            submission_block=100,
        ))
        session.add(EpochTargetSnapshot(
            id="snap-1", run_id="run-9", family_id="general_chat",
            benchmark_version="hivemind_v1", rubric_version="governance-v1",
            judge_model="local-rubric-judge", status="open",
            frozen_validator_stakes_json={},
            members_json=[{
                "hotkey": "5Hminer",
                "metadata": {"submission_id": "sub-1", "deployment_id": "dep-1"},
            }],
        ))
        session.commit()
    return db


def _request(db) -> SimpleNamespace:
    services = SimpleNamespace(db=db, settings=SimpleNamespace())
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(services=services)))


async def test_roster_is_owner_signed_and_carries_archive_hash(tmp_path, owner_kp):
    db = _seed(tmp_path)
    signed = await get_run_roster(
        _request(db), run_id="run-9", family_id="general_chat",
        validator_hotkey="5Vvalidator",
    )
    # Signed by the configured owner key, and a pinned validator verifies it.
    assert signed["owner_hotkey"] == owner_kp.ss58_address
    assert verify_roster(signed, expected_owner_hotkey=owner_kp.ss58_address) is True
    # The committed code hash for the member is the submission's archive_sha256.
    assert archive_hash_for(signed, "sub-1") == _SHA
    assert signed["roster"]["task_bundle_ref"] == "general_chat/pool-run-run-9.json"
    assert signed["roster"]["members"][0]["hotkey"] == "5Hminer"
    # Manifest rides inside the signed roster so the validator can build the pod.
    assert signed["roster"]["members"][0]["manifest_json"] == {"entry": "app:app"}


async def test_roster_404_when_no_snapshot(tmp_path, owner_kp):
    db = _seed(tmp_path)
    with pytest.raises(Exception) as exc:
        await get_run_roster(
            _request(db), run_id="run-404", family_id="general_chat",
            validator_hotkey="5Vvalidator",
        )
    assert getattr(exc.value, "status_code", None) == 404


async def test_archive_endpoint_returns_verifiable_bytes(tmp_path, owner_kp):
    db = _seed(tmp_path)
    resp = await get_submission_archive(
        _request(db), run_id="run-9", submission_id="sub-1",
        validator_hotkey="5Vvalidator",
    )
    assert resp.body == _ARCHIVE
    # The header hash lets the validator confirm against the roster commitment.
    assert resp.headers["X-Archive-Sha256"] == _SHA
    assert hashlib.sha256(resp.body).hexdigest() == _SHA


async def test_archive_404_for_unknown_submission(tmp_path, owner_kp):
    db = _seed(tmp_path)
    with pytest.raises(Exception) as exc:
        await get_submission_archive(
            _request(db), run_id="run-9", submission_id="nope",
            validator_hotkey="5Vvalidator",
        )
    assert getattr(exc.value, "status_code", None) == 404
