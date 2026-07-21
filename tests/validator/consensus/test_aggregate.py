"""Consensus-critical tests for stake-weighted aggregation + winner selection.

These guard the two properties decentralized weight-setting rests on:
  1. >50%-honest-stake Byzantine tolerance (median, not mean).
  2. Determinism — identical inputs yield the identical winner on every validator.
"""
from __future__ import annotations

from validation.validator.consensus.aggregate import (
    ValidatorReport,
    aggregate_scores,
    participating_stake,
    select_winner,
    stake_weighted_median,
    winner_weight_vector,
)


# ── stake_weighted_median ────────────────────────────────────────────────────

def test_median_single_sample():
    assert stake_weighted_median([(0.7, 100.0)]) == 0.7


def test_median_empty_or_zero_stake_is_none():
    assert stake_weighted_median([]) is None
    assert stake_weighted_median([(0.9, 0.0), (0.1, -5.0)]) is None


def test_median_crosses_at_half_stake():
    # cumulative stake: 0.1@30, 0.5@30(=60), 0.9@40 → half=50 → 0.5
    assert stake_weighted_median([(0.9, 40.0), (0.1, 30.0), (0.5, 30.0)]) == 0.5


def test_median_ignores_stake_below_the_crossing():
    # one tiny-stake outlier at 0.0 and a tiny one at 1.0 can't move a
    # majority-stake cluster at 0.6
    samples = [(0.0, 1.0), (0.6, 100.0), (1.0, 1.0)]
    assert stake_weighted_median(samples) == 0.6


# ── Byzantine tolerance: <50% dishonest stake cannot move the winner ──────────

def test_median_tolerates_dishonest_minority_stake():
    # 60% honest stake says miner is good (0.8); 40% dishonest says bad (0.0).
    # Median lands on the honest value.
    honest = [(0.8, 30.0), (0.8, 30.0)]  # 60 stake
    liars = [(0.0, 40.0)]                # 40 stake
    assert stake_weighted_median(honest + liars) == 0.8


def test_mean_would_have_been_swung_but_median_is_not():
    # Same data: the mean would be dragged to ~0.48, flipping a ranking;
    # the median holds at the honest 0.8. This is the whole point.
    samples = [(0.8, 30.0), (0.8, 30.0), (0.0, 40.0)]
    mean = sum(s * w for s, w in samples) / sum(w for _, w in samples)
    assert mean < 0.5
    assert stake_weighted_median(samples) == 0.8


def test_dishonest_majority_stake_does_move_it():
    # >50% dishonest stake CAN move the median — this is the documented
    # security boundary (honest stake must be >50%), asserted explicitly.
    samples = [(0.8, 40.0), (0.0, 60.0)]
    assert stake_weighted_median(samples) == 0.0


# ── aggregate_scores ─────────────────────────────────────────────────────────

def test_aggregate_per_miner_median_over_union():
    reports = [
        ValidatorReport("vA", 50.0, {"m1": 0.9, "m2": 0.2}),
        ValidatorReport("vB", 30.0, {"m1": 0.8, "m2": 0.3}),
        ValidatorReport("vC", 20.0, {"m1": 0.1}),  # only scored m1
    ]
    out = aggregate_scores(reports)
    # m1 samples: (0.9,50),(0.8,30),(0.1,20) sorted→0.1@20,0.8@50,0.9@100; half=50 →0.8
    assert out["m1"] == 0.8
    # m2 samples: (0.2,50),(0.3,30) sorted→0.2@50,0.3@80; half=40 →0.2
    assert out["m2"] == 0.2


def test_aggregate_drops_zero_stake_validators():
    reports = [
        ValidatorReport("vA", 0.0, {"m1": 0.0}),   # zero stake → ignored
        ValidatorReport("vB", 100.0, {"m1": 0.9}),
    ]
    assert aggregate_scores(reports) == {"m1": 0.9}


def test_participating_stake():
    reports = [
        ValidatorReport("vA", 50.0, {"m1": 0.5}),
        ValidatorReport("vB", 0.0, {"m1": 0.5}),
        ValidatorReport("vC", 30.0, {"m1": 0.5}),
    ]
    assert participating_stake(reports) == 80.0


# ── select_winner (dethrone-by-margin) ───────────────────────────────────────

def test_winner_no_incumbent_picks_top():
    assert select_winner({"a": 0.5, "b": 0.7}, incumbent=None, margin=0.05) == "b"


def test_incumbent_holds_within_margin():
    # challenger a=0.72 vs incumbent b=0.70 → 0.02 < 0.05 margin → b holds
    assert select_winner({"a": 0.72, "b": 0.70}, incumbent="b", margin=0.05) == "b"


def test_challenger_unseats_when_clearing_margin():
    # challenger a=0.76 vs incumbent b=0.70 → 0.06 >= 0.05 → a wins
    assert select_winner({"a": 0.76, "b": 0.70}, incumbent="b", margin=0.05) == "a"


def test_incumbent_on_top_keeps_crown():
    assert select_winner({"a": 0.9, "b": 0.4}, incumbent="a", margin=0.05) == "a"


def test_incumbent_absent_falls_back_to_top():
    assert select_winner({"a": 0.9, "b": 0.4}, incumbent="gone", margin=0.05) == "a"


def test_winner_empty_consensus_is_none():
    assert select_winner({}, incumbent="a", margin=0.05) is None


def test_winner_tiebreak_is_deterministic():
    # exact tie → highest score, then lexicographically smallest hotkey
    assert select_winner({"b": 0.8, "a": 0.8}, incumbent=None, margin=0.05) == "a"


# ── winner_weight_vector ─────────────────────────────────────────────────────

def test_weight_vector_winner_take_all():
    assert winner_weight_vector("a", ["a", "b", "c"], family_weight=1.0) == {"a": 1.0}


def test_weight_vector_empty_when_no_winner():
    assert winner_weight_vector(None, ["a", "b"]) == {}
    assert winner_weight_vector("ghost", ["a", "b"]) == {}  # winner not a known miner


# ── end-to-end determinism: two validators, same inputs → same winner ────────

def test_two_validators_same_inputs_same_winner():
    reports = [
        ValidatorReport("vA", 40.0, {"m1": 0.81, "m2": 0.79}),
        ValidatorReport("vB", 35.0, {"m1": 0.80, "m2": 0.78}),
        ValidatorReport("vC", 25.0, {"m1": 0.82, "m2": 0.77}),
    ]
    # Aggregate independently (order shuffled to prove order-independence).
    out1 = select_winner(aggregate_scores(reports), incumbent=None, margin=0.0)
    out2 = select_winner(aggregate_scores(list(reversed(reports))), incumbent=None, margin=0.0)
    assert out1 == out2 == "m1"
