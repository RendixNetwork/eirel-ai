"""Tests for LocalRunController — the fetch→verify→hash→deploy lifecycle, with
fake manager + http client + signer (no real cluster)."""
from __future__ import annotations

import asyncio
import hashlib

import bittensor as bt
import pytest

from shared.common.roster import build_roster, sign_roster
from validation.validator.local_exec.runtime_controller import LocalRunController


_MANIFEST = {"agent": {"name": "m"}, "family_id": "general_chat"}


def _archive(tag: bytes) -> bytes:
    return b"\x1f\x8b\x08 archive-" + tag


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class _Resp:
    def __init__(self, *, json_body=None, content=b""):
        self._json = json_body
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return self._json


class _FakeHttp:
    """Routes roster vs archive URLs to canned responses; counts calls."""

    def __init__(self, *, roster_signed, archives: dict[str, bytes]):
        self._roster = roster_signed
        self._archives = archives
        self.roster_calls = 0
        self.archive_calls = 0

    async def get(self, url, headers=None):
        if "/roster" in url:
            self.roster_calls += 1
            return _Resp(json_body=self._roster)
        for sub_id, data in self._archives.items():
            if f"/submissions/{sub_id}/archive" in url:
                self.archive_calls += 1
                return _Resp(content=data)
        return _Resp(content=b"")


class _FakeHandle:
    def __init__(self, submission_id):
        self.endpoint_url = f"http://miner-{submission_id}.local:8080"


class _FakeManager:
    def __init__(self):
        self.deployed: list[str] = []
        self.stopped: list[str] = []
        self.reconciled_with = None

    async def ensure_runtime(self, *, submission_id, deployment_id, archive_bytes, manifest,
                             provider_proxy_url, provider_proxy_token,
                             requested_cpu_millis, requested_memory_bytes):
        self.deployed.append(submission_id)
        return _FakeHandle(submission_id)

    async def stop_runtime(self, submission_id, *, reason):
        self.stopped.append(submission_id)

    async def reconcile_active_submissions(self, ids):
        self.reconciled_with = set(ids)


class _FakeSigner:
    def signed_headers(self, method, path, body_hash):
        return {"X-Hotkey": "5Vval", "X-Signature": "0xsig", "X-Timestamp": "t"}


def _signed_roster(owner_kp, members):
    roster = build_roster(
        run_id="run-9", family_id="general_chat", benchmark_version="b",
        rubric_version="r", judge_model="j", task_bundle_ref="ref",
        members=members, timestamp="t",
    )
    return sign_roster(owner_kp, roster)


def _member(hotkey, sub_id, archive_bytes):
    return {"hotkey": hotkey, "submission_id": sub_id, "deployment_id": f"dep-{sub_id}",
            "archive_sha256": _sha(archive_bytes), "manifest_json": _MANIFEST}


def _controller(owner_kp, http, manager):
    return LocalRunController(
        manager=manager, http_client=http, signer=_FakeSigner(),
        owner_hotkey=owner_kp.ss58_address,
        provider_proxy_url="http://provider-proxy:8092", provider_proxy_token="tok",
    )


def test_ensure_run_deploys_verified_members():
    owner = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    a, b = _archive(b"A"), _archive(b"B")
    signed = _signed_roster(owner, [_member("5Ha", "sub-a", a), _member("5Hb", "sub-b", b)])
    http = _FakeHttp(roster_signed=signed, archives={"sub-a": a, "sub-b": b})
    mgr = _FakeManager()
    ctl = _controller(owner, http, mgr)

    res = asyncio.run(ctl.ensure_run(
        run_id="run-9", family_id="general_chat", owner_url="http://owner",
        wanted_hotkeys={"5Ha", "5Hb"},
    ))
    assert res.endpoint_for("5Ha") == "http://miner-sub-a.local:8080"
    assert res.deployment_id_for("5Hb") == "dep-sub-b"
    assert set(mgr.deployed) == {"sub-a", "sub-b"}
    assert res.failed == {}


def test_archive_hash_mismatch_is_refused_not_deployed():
    owner = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    a = _archive(b"A")
    signed = _signed_roster(owner, [_member("5Ha", "sub-a", a)])
    # Serve DIFFERENT bytes than the roster committed.
    http = _FakeHttp(roster_signed=signed, archives={"sub-a": _archive(b"TAMPERED")})
    mgr = _FakeManager()
    res = asyncio.run(_controller(owner, http, mgr).ensure_run(
        run_id="run-9", family_id="general_chat", owner_url="http://owner",
        wanted_hotkeys={"5Ha"},
    ))
    assert mgr.deployed == []
    assert "5Ha" in res.failed and "hash mismatch" in res.failed["5Ha"]


def test_wanted_hotkeys_bounds_footprint_to_claim_intersection():
    owner = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    a, b = _archive(b"A"), _archive(b"B")
    signed = _signed_roster(owner, [_member("5Ha", "sub-a", a), _member("5Hb", "sub-b", b)])
    http = _FakeHttp(roster_signed=signed, archives={"sub-a": a, "sub-b": b})
    mgr = _FakeManager()
    # Only asked to score 5Ha → only sub-a is booted.
    res = asyncio.run(_controller(owner, http, mgr).ensure_run(
        run_id="run-9", family_id="general_chat", owner_url="http://owner",
        wanted_hotkeys={"5Ha"},
    ))
    assert mgr.deployed == ["sub-a"]
    assert res.endpoint_for("5Hb") is None


def test_unverifiable_roster_refuses_whole_run():
    owner = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    attacker = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    a = _archive(b"A")
    # Roster signed by attacker but the controller pins the real owner hotkey.
    signed = _signed_roster(attacker, [_member("5Ha", "sub-a", a)])
    http = _FakeHttp(roster_signed=signed, archives={"sub-a": a})
    mgr = _FakeManager()
    ctl = _controller(owner, http, mgr)  # owner_hotkey = real owner
    with pytest.raises(RuntimeError):
        asyncio.run(ctl.ensure_run(
            run_id="run-9", family_id="general_chat", owner_url="http://owner",
            wanted_hotkeys={"5Ha"},
        ))
    assert mgr.deployed == []


def test_ensure_run_is_memoized_per_run():
    owner = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    a = _archive(b"A")
    signed = _signed_roster(owner, [_member("5Ha", "sub-a", a)])
    http = _FakeHttp(roster_signed=signed, archives={"sub-a": a})
    mgr = _FakeManager()
    ctl = _controller(owner, http, mgr)

    async def _run():
        r1 = await ctl.ensure_run(run_id="run-9", family_id="general_chat",
                                  owner_url="http://owner", wanted_hotkeys={"5Ha"})
        r2 = await ctl.ensure_run(run_id="run-9", family_id="general_chat",
                                  owner_url="http://owner", wanted_hotkeys={"5Ha"})
        return r1, r2

    r1, r2 = asyncio.run(_run())
    assert r1 is r2
    assert http.roster_calls == 1   # second call served from cache
    assert mgr.deployed == ["sub-a"]


def test_teardown_stops_each_submission():
    owner = bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())
    a = _archive(b"A")
    signed = _signed_roster(owner, [_member("5Ha", "sub-a", a)])
    http = _FakeHttp(roster_signed=signed, archives={"sub-a": a})
    mgr = _FakeManager()
    ctl = _controller(owner, http, mgr)

    async def _run():
        await ctl.ensure_run(run_id="run-9", family_id="general_chat",
                             owner_url="http://owner", wanted_hotkeys={"5Ha"})
        await ctl.teardown_run("run-9")

    asyncio.run(_run())
    assert mgr.stopped == ["sub-a"]
