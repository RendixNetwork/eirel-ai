"""Tests for on-chain score-hash commitment (anti-equivocation core)."""
from __future__ import annotations

from validation.validator.consensus.commitment import (
    build_commitment_payload,
    commit_score_hash,
    fetch_all_commitments,
    parse_commitment_payload,
    score_commitment_hash,
    verify_scores_against_commitment,
)


_SCORES = {"5Ha": 0.81, "5Hb": 0.42}


def test_hash_is_deterministic_and_order_independent():
    h1 = score_commitment_hash(run_id="run-9", family_id="general_chat", scores={"a": 0.5, "b": 0.6})
    h2 = score_commitment_hash(run_id="run-9", family_id="general_chat", scores={"b": 0.6, "a": 0.5})
    assert h1 == h2 and len(h1) == 64


def test_hash_changes_with_scores_run_or_family():
    base = score_commitment_hash(run_id="run-9", family_id="general_chat", scores=_SCORES)
    assert base != score_commitment_hash(run_id="run-9", family_id="general_chat", scores={"5Ha": 0.80, "5Hb": 0.42})
    assert base != score_commitment_hash(run_id="run-10", family_id="general_chat", scores=_SCORES)
    assert base != score_commitment_hash(run_id="run-9", family_id="coding", scores=_SCORES)


def test_payload_build_parse_roundtrip():
    payload = build_commitment_payload(run_id="run-9", family_id="general_chat", scores=_SCORES)
    assert payload.startswith("eirel/scores/v1:run-9:")
    parsed = parse_commitment_payload(payload)
    assert parsed is not None
    run_id, digest = parsed
    assert run_id == "run-9"
    assert digest == score_commitment_hash(run_id="run-9", family_id="general_chat", scores=_SCORES)


def test_parse_rejects_malformed():
    assert parse_commitment_payload(None) is None
    assert parse_commitment_payload("") is None
    assert parse_commitment_payload("not-ours:run-9:" + "a" * 64) is None
    assert parse_commitment_payload("eirel/scores/v1:run-9:tooshort") is None
    assert parse_commitment_payload("eirel/scores/v1:" + "a" * 64) is None  # missing run_id


def test_verify_matches_committed_scores():
    payload = build_commitment_payload(run_id="run-9", family_id="general_chat", scores=_SCORES)
    assert verify_scores_against_commitment(
        run_id="run-9", family_id="general_chat", scores=_SCORES, committed_payload=payload,
    ) is True


def test_verify_rejects_equivocation_wrong_run_and_missing():
    payload = build_commitment_payload(run_id="run-9", family_id="general_chat", scores=_SCORES)
    # equivocation: different scores served than committed
    assert verify_scores_against_commitment(
        run_id="run-9", family_id="general_chat",
        scores={"5Ha": 0.10, "5Hb": 0.99}, committed_payload=payload,
    ) is False
    # commitment is for a different run
    assert verify_scores_against_commitment(
        run_id="run-10", family_id="general_chat", scores=_SCORES, committed_payload=payload,
    ) is False
    # no commitment at all
    assert verify_scores_against_commitment(
        run_id="run-9", family_id="general_chat", scores=_SCORES, committed_payload=None,
    ) is False


class _FakeSubtensor:
    def __init__(self, all_commitments=None):
        self.committed = []
        self._all = all_commitments or {}

    def commit(self, *, wallet, netuid, data):
        self.committed.append((netuid, data))
        return True

    def get_all_commitments(self, netuid, block=None):
        return self._all


def test_commit_score_hash_publishes_payload():
    st = _FakeSubtensor()
    ok = commit_score_hash(st, object(), netuid=7, run_id="run-9", family_id="general_chat", scores=_SCORES)
    assert ok is True
    assert st.committed == [(7, build_commitment_payload(run_id="run-9", family_id="general_chat", scores=_SCORES))]


def test_fetch_all_commitments_normalizes():
    st = _FakeSubtensor(all_commitments={"5Hpeer": "eirel/scores/v1:run-9:" + "a" * 64})
    out = fetch_all_commitments(st, netuid=7)
    assert out == {"5Hpeer": "eirel/scores/v1:run-9:" + "a" * 64}
