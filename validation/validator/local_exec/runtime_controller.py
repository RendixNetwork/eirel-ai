"""LocalRunController — deploys miner submissions into the validator's own
cluster for decentralized execution.

Per run, it: fetches the owner-signed roster, verifies the owner signature
(anti-equivocation), and for each member the validator is actually asked to
score (roster ∩ claimed hotkeys — bounds the footprint), pulls the submission
archive, checks its bytes hash to the roster-committed ``archive_sha256``
(refuses tampered code), and deploys it via the reused
``KubernetesMinerRuntimeManager`` pointed at the validator-local provider-proxy.
It exposes ``{hotkey -> local endpoint}`` so the engine can redirect invocation,
and tears the pods down when the run drains.

The class is dependency-injected (manager, http client, signer) so the
fetch→verify→hash→deploy logic is unit-testable without a real cluster;
``build_local_run_controller`` wires the real components from env.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from shared.common.manifest import SubmissionManifest
from shared.common.roster import verify_roster

logger = logging.getLogger(__name__)


@dataclass
class RunEndpoints:
    """Per-run result the engine consumes: where each miner runs locally, the
    deployment id used for cost-tag attribution, and members that failed to
    build/boot/verify (scored as ``error``, like today's never-ready path)."""

    run_id: str
    endpoint_by_hotkey: dict[str, str] = field(default_factory=dict)
    deployment_id_by_hotkey: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    submission_ids: set[str] = field(default_factory=set)

    def endpoint_for(self, hotkey: str) -> str | None:
        return self.endpoint_by_hotkey.get(hotkey)

    def deployment_id_for(self, hotkey: str) -> str | None:
        return self.deployment_id_by_hotkey.get(hotkey)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LocalRunController:
    def __init__(
        self,
        *,
        manager: Any,
        http_client: Any,
        signer: Any,
        owner_hotkey: str | None,
        provider_proxy_url: str,
        provider_proxy_token: str,
        cpu_millis: int = 1000,
        memory_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> None:
        self._manager = manager
        self._http = http_client
        self._signer = signer
        self._owner_hotkey = owner_hotkey or None
        self._provider_proxy_url = provider_proxy_url
        self._provider_proxy_token = provider_proxy_token
        self._cpu_millis = cpu_millis
        self._memory_bytes = memory_bytes
        self._runs: dict[str, RunEndpoints] = {}
        self._build_locks: dict[str, asyncio.Lock] = {}
        self._guard = asyncio.Lock()

    # ── public lifecycle ─────────────────────────────────────────────────────

    async def ensure_run(
        self, *, run_id: str, family_id: str, owner_url: str, wanted_hotkeys: set[str] | None
    ) -> RunEndpoints:
        """Idempotent per run_id: fetch+verify roster, deploy the wanted members,
        return the endpoint map. Concurrent first-task callers await the same
        build (per-run lock)."""
        async with self._guard:
            lock = self._build_locks.setdefault(run_id, asyncio.Lock())
        async with lock:
            cached = self._runs.get(run_id)
            if cached is not None:
                return cached
            state = await self._build_run(
                run_id=run_id, family_id=family_id, owner_url=owner_url,
                wanted_hotkeys=wanted_hotkeys,
            )
            self._runs[run_id] = state
            return state

    async def teardown_run(self, run_id: str) -> None:
        state = self._runs.pop(run_id, None)
        if state is None:
            return
        for submission_id in state.submission_ids:
            try:
                await self._manager.stop_runtime(submission_id, reason="run_complete")
            except Exception as exc:  # noqa: BLE001 — teardown is best-effort
                logger.warning("local-exec: stop_runtime failed for %s: %s", submission_id, exc)
        async with self._guard:
            self._build_locks.pop(run_id, None)

    async def reconcile(self, active_run_ids: set[str]) -> None:
        """GC pods from runs no longer active (crash recovery / leaked pods)."""
        active_submissions: set[str] = set()
        for run_id in active_run_ids:
            state = self._runs.get(run_id)
            if state is not None:
                active_submissions |= state.submission_ids
        try:
            await self._manager.reconcile_active_submissions(active_submissions)
        except Exception as exc:  # noqa: BLE001
            logger.warning("local-exec: reconcile failed: %s", exc)

    # ── internals ────────────────────────────────────────────────────────────

    async def _build_run(
        self, *, run_id: str, family_id: str, owner_url: str, wanted_hotkeys: set[str] | None
    ) -> RunEndpoints:
        state = RunEndpoints(run_id=run_id)
        signed = await self._fetch_roster(owner_url, run_id, family_id)
        if not verify_roster(signed, expected_owner_hotkey=self._owner_hotkey):
            # An unverifiable roster means we can't trust who/what to run — refuse
            # the whole run rather than execute unattested code.
            raise RuntimeError(
                f"roster signature verification failed for run={run_id} "
                f"(expected owner {self._owner_hotkey})"
            )
        members = (signed.get("roster") or {}).get("members") or []
        for member in members:
            hotkey = str(member.get("hotkey") or "")
            if not hotkey:
                continue
            if wanted_hotkeys is not None and hotkey not in wanted_hotkeys:
                continue  # only boot what this validator was asked to score
            await self._deploy_member(state, owner_url, run_id, member)
        logger.info(
            "local-exec run=%s deployed=%d failed=%d",
            run_id, len(state.endpoint_by_hotkey), len(state.failed),
        )
        return state

    async def _deploy_member(
        self, state: RunEndpoints, owner_url: str, run_id: str, member: dict[str, Any]
    ) -> None:
        hotkey = str(member["hotkey"])
        submission_id = str(member["submission_id"])
        deployment_id = str(member.get("deployment_id") or "") or submission_id
        committed_sha = str(member.get("archive_sha256") or "")
        try:
            archive = await self._fetch_archive(owner_url, run_id, submission_id)
            actual_sha = _sha256_hex(archive)
            if actual_sha != committed_sha:
                state.failed[hotkey] = "archive hash mismatch vs signed roster"
                logger.warning(
                    "local-exec run=%s sub=%s REFUSED: archive %s != committed %s",
                    run_id, submission_id, actual_sha[:12], committed_sha[:12],
                )
                return
            manifest = SubmissionManifest.model_validate(member.get("manifest_json") or {})
            handle = await self._manager.ensure_runtime(
                submission_id=submission_id,
                deployment_id=deployment_id,  # == submission_id so runtime_handle keys line up
                archive_bytes=archive,
                manifest=manifest,
                provider_proxy_url=self._provider_proxy_url,
                provider_proxy_token=self._provider_proxy_token,
                requested_cpu_millis=self._cpu_millis,
                requested_memory_bytes=self._memory_bytes,
            )
            state.endpoint_by_hotkey[hotkey] = handle.endpoint_url
            state.deployment_id_by_hotkey[hotkey] = deployment_id
            state.submission_ids.add(submission_id)
        except Exception as exc:  # noqa: BLE001 — one bad submission must not abort the run
            state.failed[hotkey] = str(exc)
            logger.warning("local-exec run=%s sub=%s deploy failed: %s", run_id, submission_id, exc)

    async def _fetch_roster(self, owner_url: str, run_id: str, family_id: str) -> dict:
        path = f"/v1/runs/{run_id}/roster?family_id={family_id}"
        resp = await self._http.get(
            f"{owner_url.rstrip('/')}{path}", headers=self._signed_get(path)
        )
        resp.raise_for_status()
        return resp.json()

    async def _fetch_archive(self, owner_url: str, run_id: str, submission_id: str) -> bytes:
        path = f"/v1/runs/{run_id}/submissions/{submission_id}/archive"
        resp = await self._http.get(
            f"{owner_url.rstrip('/')}{path}", headers=self._signed_get(path)
        )
        resp.raise_for_status()
        return resp.content

    def _signed_get(self, path: str) -> dict[str, str]:
        # Same hotkey-signed header scheme the engine uses for owner-api reads.
        # The owner verifies the signature over ``request.url.path`` (no query),
        # so sign the bare path — signing ``?family_id=`` too yields a 401.
        return self._signer.signed_headers("GET", path.split("?", 1)[0], _sha256_hex(b""))


def build_local_run_controller(signer: Any) -> LocalRunController:
    """Wire the real components from env (used by the engine in local exec)."""
    import httpx

    from infra.miner_runtime.runtime_manager import KubernetesMinerRuntimeManager

    manager = KubernetesMinerRuntimeManager(
        kubeconfig_path=os.getenv("EIREL_VALIDATOR_KUBECONFIG_PATH") or None,
        namespace=os.getenv("EIREL_VALIDATOR_RUNTIME_NAMESPACE", "eirel-miners"),
        system_namespace=os.getenv("EIREL_VALIDATOR_RUNTIME_SYSTEM_NAMESPACE", "eirel-system"),
        control_plane_namespace=os.getenv(
            "EIREL_VALIDATOR_RUNTIME_CONTROL_PLANE_NAMESPACE", "eirel-system"
        ),
        runtime_image=os.getenv("EIREL_VALIDATOR_RUNTIME_IMAGE", "eirel-miner-runtime:latest"),
        shared_secret_name=os.getenv("EIREL_VALIDATOR_RUNTIME_SHARED_SECRET_NAME", "eirel-runtime-shared"),
        service_domain=os.getenv("EIREL_VALIDATOR_RUNTIME_SERVICE_DOMAIN", "svc.cluster.local"),
        health_timeout_seconds=float(os.getenv("EIREL_VALIDATOR_RUNTIME_HEALTH_TIMEOUT_SECONDS", "300")),
    )
    # Long read timeout — archives can be up to the 200MB submission cap.
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, read=300.0))
    return LocalRunController(
        manager=manager,
        http_client=http_client,
        signer=signer,
        owner_hotkey=os.getenv("EIREL_OWNER_HOTKEY") or None,
        provider_proxy_url=os.getenv("EIREL_LOCAL_PROVIDER_PROXY_URL", "http://provider-proxy:8092"),
        provider_proxy_token=os.getenv("EIREL_LOCAL_PROVIDER_PROXY_TOKEN", ""),
        cpu_millis=int(os.getenv("EIREL_VALIDATOR_RUNTIME_SUBMISSION_CPU_MILLIS", "1000")),
        memory_bytes=int(os.getenv("EIREL_VALIDATOR_RUNTIME_SUBMISSION_MEMORY_MB", "2048")) * 1024 * 1024,
    )
