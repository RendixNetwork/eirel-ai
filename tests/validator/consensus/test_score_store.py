"""Tests for the validator-local score store."""
from __future__ import annotations

import pytest

from validation.validator.consensus.score_store import ScoreStore, _coalesce_score


def test_coalesce_prefers_final_task_score():
    assert _coalesce_score({"final_task_score": 0.7, "agreement_score": 0.3}) == 0.7
    assert _coalesce_score({"agreement_score": 0.3}) == 0.3
    assert _coalesce_score({"final_task_score": 0.0}) == 0.0  # 0.0 is a real score
    assert _coalesce_score({"verdict": "error"}) is None


def test_record_and_score_map_means_over_tasks():
    s = ScoreStore()
    s.record("run-1", "general_chat", [
        {"miner_hotkey": "m1", "final_task_score": 0.8},
        {"miner_hotkey": "m2", "final_task_score": 0.2},
    ])
    s.record("run-1", "general_chat", [
        {"miner_hotkey": "m1", "final_task_score": 0.6},   # m1 mean → 0.7
        {"miner_hotkey": "m2", "agreement_score": 0.4},    # m2 mean → 0.3
    ])
    assert s.score_map("run-1", "general_chat") == pytest.approx({"m1": 0.7, "m2": 0.3})


def test_record_skips_missing_hotkey_and_score():
    s = ScoreStore()
    n = s.record("run-1", "f", [
        {"miner_hotkey": "", "final_task_score": 0.9},   # no hotkey
        {"miner_hotkey": "m1"},                           # no score
        {"miner_hotkey": "m2", "final_task_score": 0.5},  # ok
    ])
    assert n == 1
    assert s.score_map("run-1", "f") == {"m2": 0.5}


def test_record_no_op_on_empty_inputs():
    s = ScoreStore()
    assert s.record("", "f", [{"miner_hotkey": "m"}]) == 0
    assert s.record("run", "", [{"miner_hotkey": "m"}]) == 0
    assert s.record("run", "f", []) == 0


def test_score_map_unknown_run_is_empty():
    assert ScoreStore().score_map("nope", "f") == {}


def test_prune_drops_runs_not_kept():
    s = ScoreStore()
    s.record("run-1", "f", [{"miner_hotkey": "m", "final_task_score": 0.5}])
    s.record("run-2", "f", [{"miner_hotkey": "m", "final_task_score": 0.5}])
    dropped = s.prune(keep={"run-2"})
    assert dropped == 1
    assert s.score_map("run-1", "f") == {}
    assert s.score_map("run-2", "f") == {"m": 0.5}


def test_persist_and_load_roundtrip(tmp_path):
    s = ScoreStore()
    s.record("run-1", "general_chat", [
        {"miner_hotkey": "m1", "final_task_score": 0.8},
        {"miner_hotkey": "m1", "final_task_score": 0.6},
        {"miner_hotkey": "m2", "final_task_score": 0.2},
    ])
    path = tmp_path / "scores.json"
    s.persist(path)

    s2 = ScoreStore()
    s2.load(path)
    assert s2.score_map("run-1", "general_chat") == pytest.approx({"m1": 0.7, "m2": 0.2})


def test_load_missing_or_corrupt_file_is_safe(tmp_path):
    s = ScoreStore()
    s.load(tmp_path / "absent.json")  # no raise
    assert s.runs() == []
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    s.load(bad)  # no raise
    assert s.runs() == []
