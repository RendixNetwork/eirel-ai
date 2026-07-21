"""Tests for the durable signed score archive."""
from __future__ import annotations

import bittensor as bt

from validation.validator.consensus.archive import ScoreArchive
from validation.validator.consensus.commitment import (
    build_commitment_payload,
    verify_scores_against_commitment,
)
from validation.validator.consensus.gossip import sign_scores, verify_report


def test_write_read_roundtrip(tmp_path):
    arch = ScoreArchive(tmp_path)
    report = {"run_id": "run-9", "family_id": "general_chat", "scores": {"m": 0.7},
              "validator_hotkey": "5V", "timestamp": "t", "signature": "0xab"}
    assert arch.write(report) is True
    assert arch.read("run-9") == report
    assert arch.read("run-404") is None
    assert arch.runs() == ["run-9"]


def test_write_rejects_missing_run_id(tmp_path):
    arch = ScoreArchive(tmp_path)
    assert arch.write({"scores": {}}) is False
    assert arch.runs() == []


def test_run_id_is_sanitized_no_path_escape(tmp_path):
    arch = ScoreArchive(tmp_path / "archive")
    # A crafted run_id must not write outside the archive directory.
    arch.write({"run_id": "../../etc/run", "scores": {}})
    # Nothing escaped the archive dir; the parent has no stray files.
    assert not (tmp_path / "etc").exists()
    written = list((tmp_path / "archive").glob("*.json"))
    assert len(written) == 1
    assert written[0].parent == (tmp_path / "archive")


def test_archived_report_is_verifiable_and_matches_commitment(tmp_path):
    """The audit property: the archived SIGNED report is the pre-image of the
    on-chain commitment — its signature verifies and its scores hash to the
    committed digest."""
    kp = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    scores = {"5Ha": 0.83, "5Hb": 0.41}
    report = sign_scores(kp, run_id="run-9", family_id="general_chat",
                         scores=scores, timestamp="2026-06-24T00:00:00Z")
    arch = ScoreArchive(tmp_path)
    arch.write(report)

    fetched = arch.read("run-9")
    # 1. signature verifies (authenticity survives the disk round-trip)
    assert verify_report(fetched) is True
    # 2. its scores hash to what the validator would commit on-chain
    committed = build_commitment_payload(run_id="run-9", family_id="general_chat", scores=scores)
    assert verify_scores_against_commitment(
        run_id="run-9", family_id="general_chat",
        scores=fetched["scores"], committed_payload=committed,
    ) is True
