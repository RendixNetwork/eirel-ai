"""Persistence + signing of the shadow-mode divergence gate evidence."""
from __future__ import annotations

import bittensor as bt

from validation.validator.consensus.divergence import (
    DivergenceTracker,
    sign_divergence,
    verify_divergence,
)


def _populate() -> DivergenceTracker:
    t = DivergenceTracker(window=50)
    t.record(run_id="run-7", local_winner="A", owner_winner="A",
             local_scores={"A": 0.9, "B": 0.4}, owner_scores={"A": 1.0, "B": 0.0})
    t.record(run_id="run-8", local_winner="A", owner_winner="B")  # disagreement
    return t


def test_persist_load_roundtrip(tmp_path):
    t = _populate()
    path = tmp_path / "div.json"
    t.persist(path)

    restored = DivergenceTracker(window=50)
    restored.load(path)
    assert restored.n_runs() == 2
    assert restored.agreement_rate() == t.agreement_rate() == 0.5
    assert [r.run_id for r in restored.ordered_records()] == ["run-7", "run-8"]


def test_load_missing_is_noop(tmp_path):
    t = DivergenceTracker(window=50)
    t.load(tmp_path / "nope.json")  # must not raise
    assert t.n_runs() == 0


def test_owner_scores_light_up_rank_correlation():
    t = DivergenceTracker(window=50)
    t.record(run_id="r", local_winner="A", owner_winner="A",
             local_scores={"A": 0.9, "B": 0.4, "C": 0.1},
             owner_scores={"A": 1.0, "B": 0.5, "C": 0.2})
    # ≥2 common miners → rank ρ populates (perfect agreement here → 1.0)
    assert t.mean_rank_correlation() == 1.0


def test_sign_and_verify_summary_roundtrip():
    kp = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    signed = sign_divergence(kp, _populate(), weight_mode="shadow", timestamp="t")
    assert signed["validator_hotkey"] == kp.ss58_address
    assert signed["summary"]["n_runs"] == 2
    assert signed["summary"]["winner_agreement"] == 0.5
    assert verify_divergence(signed) is True
    assert verify_divergence(signed, expected_hotkey=kp.ss58_address) is True


def test_verify_rejects_tampered_summary_or_wrong_hotkey():
    kp = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    other = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    signed = sign_divergence(kp, _populate(), weight_mode="shadow", timestamp="t")
    # tamper the agreement rate after signing
    tampered = {**signed, "summary": {**signed["summary"], "winner_agreement": 1.0}}
    assert verify_divergence(tampered) is False
    # pinned to a different owner hotkey
    assert verify_divergence(signed, expected_hotkey=other.ss58_address) is False
