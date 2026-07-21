"""Tests for shadow-mode divergence metrics + the running tracker."""
from __future__ import annotations

import pytest

from validation.validator.consensus.divergence import (
    DivergenceTracker,
    spearman_rank_correlation,
    top1_agreement,
    topk_overlap,
)


def test_top1_agreement():
    assert top1_agreement("a", "a") is True
    assert top1_agreement("a", "b") is False
    assert top1_agreement(None, None) is True       # neither side picked
    assert top1_agreement("a", None) is False        # one-sided


def test_spearman_identical_and_reversed():
    a = {"x": 0.9, "y": 0.5, "z": 0.1}
    assert spearman_rank_correlation(a, a) == pytest.approx(1.0)
    rev = {"x": 0.1, "y": 0.5, "z": 0.9}
    assert spearman_rank_correlation(a, rev) == pytest.approx(-1.0)


def test_spearman_needs_two_common_keys():
    assert spearman_rank_correlation({"x": 1.0}, {"x": 1.0}) is None
    assert spearman_rank_correlation({"x": 1.0}, {"y": 1.0}) is None


def test_spearman_handles_ties_no_variance():
    # All tied on one side → no rank variance → treated as agreement (1.0).
    a = {"x": 0.5, "y": 0.5, "z": 0.5}
    b = {"x": 0.9, "y": 0.5, "z": 0.1}
    assert spearman_rank_correlation(a, b) == pytest.approx(1.0)


def test_topk_overlap():
    a = {"x": 0.9, "y": 0.5, "z": 0.1, "w": 0.05}
    b = {"x": 0.8, "y": 0.6, "z": 0.2, "w": 0.9}   # top-2 = {x,w} vs a's {x,y}
    assert topk_overlap(a, a, 2) == pytest.approx(1.0)
    assert topk_overlap(a, b, 2) == pytest.approx(1 / 3)  # share {x}, union {x,y,w}


def test_tracker_agreement_rate_and_summary():
    t = DivergenceTracker(window=10)
    assert t.agreement_rate() is None
    t.record(run_id="r1", local_winner="a", owner_winner="a")
    t.record(run_id="r2", local_winner="a", owner_winner="b")
    t.record(run_id="r3", local_winner="c", owner_winner="c")
    assert t.n_runs() == 3
    assert t.agreement_rate() == pytest.approx(2 / 3)
    assert "winner_agreement=67%" in t.summary()


def test_tracker_dedupes_rearmed_run():
    t = DivergenceTracker(window=10)
    t.record(run_id="r1", local_winner="a", owner_winner="b")  # disagree
    t.record(run_id="r1", local_winner="a", owner_winner="a")  # re-armed → agree
    assert t.n_runs() == 1
    assert t.agreement_rate() == pytest.approx(1.0)


def test_tracker_window_bounds_memory():
    t = DivergenceTracker(window=3)
    for i in range(5):
        t.record(run_id=f"r{i}", local_winner="a", owner_winner="a")
    assert t.n_runs() == 3  # only the last 3 kept


def test_tracker_records_rank_correlation_when_both_maps_present():
    t = DivergenceTracker()
    t.record(
        run_id="r1", local_winner="x", owner_winner="x",
        local_scores={"x": 0.9, "y": 0.5, "z": 0.1},
        owner_scores={"x": 0.8, "y": 0.6, "z": 0.2},
    )
    assert t.mean_rank_correlation() == pytest.approx(1.0)
