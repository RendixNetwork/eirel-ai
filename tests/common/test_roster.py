"""Tests for the owner-signed run roster (anti-equivocation core).

The property under test: a validator that pins the owner hotkey can detect ANY
tampering with which submissions compete or what code each one is — a changed
archive hash, an added/removed member, a wrong owner identity, or a forged
signature all fail verification.
"""
from __future__ import annotations

import bittensor as bt

from shared.common.roster import (
    archive_hash_for,
    build_roster,
    canonical_roster_bytes,
    sign_roster,
    verify_roster,
)


def _kp():
    return bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())


def _roster(members):
    return build_roster(
        run_id="run-9",
        family_id="general_chat",
        benchmark_version="hivemind_v1",
        rubric_version="governance-v1",
        judge_model="local-rubric-judge",
        task_bundle_ref="general_chat/pool-run-run-9.json",
        members=members,
        timestamp="2026-06-24T00:00:00+00:00",
    )


_MEMBERS = [
    {"hotkey": "5Bminer", "submission_id": "sub-b", "deployment_id": "dep-b",
     "archive_sha256": "b" * 64, "manifest_json": {"entry_module": "app", "port": 8080}},
    {"hotkey": "5Aminer", "submission_id": "sub-a", "deployment_id": "dep-a",
     "archive_sha256": "a" * 64, "manifest_json": {"entry_module": "app", "port": 9090}},
]


def test_build_roster_sorts_members_deterministically():
    # Same members, opposite input order → identical canonical bytes.
    r1 = _roster(_MEMBERS)
    r2 = _roster(list(reversed(_MEMBERS)))
    assert canonical_roster_bytes(r1) == canonical_roster_bytes(r2)
    assert [m["hotkey"] for m in r1["members"]] == ["5Aminer", "5Bminer"]


def test_sign_verify_roundtrip():
    kp = _kp()
    signed = sign_roster(kp, _roster(_MEMBERS))
    assert signed["owner_hotkey"] == kp.ss58_address
    assert verify_roster(signed) is True
    assert verify_roster(signed, expected_owner_hotkey=kp.ss58_address) is True


def test_verify_fails_on_tampered_archive_hash():
    kp = _kp()
    signed = sign_roster(kp, _roster(_MEMBERS))
    # Owner (or a MITM) swaps one member's committed code hash.
    signed["roster"]["members"][0]["archive_sha256"] = "f" * 64
    assert verify_roster(signed) is False


def test_manifest_is_signed_and_tamper_evident():
    kp = _kp()
    roster = _roster(_MEMBERS)
    # Manifest is carried per member (so the validator can build the pod).
    assert roster["members"][0]["manifest_json"] == {"entry_module": "app", "port": 9090}
    signed = sign_roster(kp, roster)
    # Swapping the entry module (e.g. to hijack what code runs) breaks the sig.
    signed["roster"]["members"][0]["manifest_json"]["entry_module"] = "evil"
    assert verify_roster(signed) is False


def test_verify_fails_on_added_or_removed_member():
    kp = _kp()
    signed = sign_roster(kp, _roster(_MEMBERS))
    signed["roster"]["members"].append(
        {"hotkey": "5Cevil", "submission_id": "sub-c", "deployment_id": "", "archive_sha256": "c" * 64}
    )
    assert verify_roster(signed) is False

    signed2 = sign_roster(kp, _roster(_MEMBERS))
    signed2["roster"]["members"].pop()
    assert verify_roster(signed2) is False


def test_verify_fails_on_wrong_pinned_owner():
    kp = _kp()
    other = _kp()
    signed = sign_roster(kp, _roster(_MEMBERS))
    # Validator pinned a different owner hotkey than the one that signed.
    assert verify_roster(signed, expected_owner_hotkey=other.ss58_address) is False


def test_verify_fails_on_forged_signature():
    # Attacker signs with their own key but claims the real owner's hotkey.
    owner = _kp()
    attacker = _kp()
    signed = sign_roster(attacker, _roster(_MEMBERS))
    signed["owner_hotkey"] = owner.ss58_address  # lie about who signed it
    assert verify_roster(signed) is False
    assert verify_roster(signed, expected_owner_hotkey=owner.ss58_address) is False


def test_verify_fails_on_malformed_envelope():
    assert verify_roster({}) is False
    assert verify_roster({"roster": "not-a-dict", "owner_hotkey": "x", "signature": "0x00"}) is False
    kp = _kp()
    signed = sign_roster(kp, _roster(_MEMBERS))
    signed["signature"] = "0xnothex"
    assert verify_roster(signed) is False


def test_archive_hash_for_lookup():
    kp = _kp()
    signed = sign_roster(kp, _roster(_MEMBERS))
    assert archive_hash_for(signed, "sub-a") == "a" * 64
    assert archive_hash_for(signed, "sub-b") == "b" * 64
    assert archive_hash_for(signed, "sub-missing") is None
