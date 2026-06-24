from __future__ import annotations

"""Owner API composition root.

Lifespan management, middleware, and router mounting.
All endpoint handlers live in ``owner_api.routers.*``.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import os
import uvicorn
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

from shared.common.config import get_settings
from shared.common.artifacts import create_artifact_store
from shared.common.http_control import SlidingWindowRateLimiter
from shared.common.database import Database
from shared.common.migrations import run_migrations
from control_plane.owner_api.managed import ManagedOwnerServices
from control_plane.owner_api.deployment import ManagedDeploymentRuntimeManager
from control_plane.owner_api.routers import (
    health,
    submissions,
    deployments,
    dashboard,
    evaluation_tasks,
    runs,
    scoring,
    serving,
    workflows,
    operator,
    runtime,
    validators,
    internal,
    internal_eval,
    checkpoints,
    roster,
)
from shared.common.request_context import RequestIdMiddleware
from shared.common.security import create_replay_protector
from infra.miner_runtime.runtime_manager import DockerMinerRuntimeManager, KubernetesMinerRuntimeManager
from control_plane.owner_api.operations.cleanup_tasks import (
    _reap_pending_runtime_stops,
    _retry_pending_capacity,
)


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


_MAX_REQUEST_BODY = 250 * 1024 * 1024  # 250 MB


class RawBodyCaptureMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        body = b""
        early_disconnect_message: Message | None = None
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                early_disconnect_message = message
                break
            body += message.get("body", b"")
            if len(body) > _MAX_REQUEST_BODY:
                await send({
                    "type": "http.response.start",
                    "status": 413,
                    "headers": [[b"content-type", b"text/plain"]],
                })
                await send({
                    "type": "http.response.body",
                    "body": b"Request body too large",
                })
                return
            if not message.get("more_body", False):
                break
        scope["cached_body"] = body
        delivered = False

        async def replay_receive() -> Message:
            """Replay the captured body, then transparently forward.

            After the body has been replayed, fall back to the real
            ``receive`` so the inner app (typically FastAPI's
            StreamingResponse) can poll for genuine ``http.disconnect``
            events. The previous implementation synthesised a disconnect
            on every post-body call, which FastAPI interpreted as the
            client going away and used to abort the response — breaking
            any streaming endpoint that awaited between yields.
            """
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            if early_disconnect_message is not None:
                return early_disconnect_message
            return await receive()

        await self.app(scope, replay_receive, send)


# ---------------------------------------------------------------------------
# Background tasks
# ---------------------------------------------------------------------------


async def _runtime_capacity_refresh_loop(app: FastAPI) -> None:
    services: ManagedOwnerServices = app.state.services
    interval = max(5.0, services.settings.owner_runtime_capacity_refresh_interval_seconds)
    while True:
        try:
            await services.refresh_runtime_node_inventory()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("runtime capacity refresh failed")
        await asyncio.sleep(interval)


async def _runtime_remediation_loop(app: FastAPI) -> None:
    services: ManagedOwnerServices = app.state.services
    interval = max(
        5.0,
        float(services.settings.workflow_runtime_auto_remediation_interval_seconds),
    )
    while True:
        try:
            if services.settings.workflow_runtime_auto_remediation_enabled:
                await operator._execute_runtime_remediation_policy(
                    app,
                    dry_run=False,
                    reason="auto_policy_loop",
                    run_id=None,
                    workflow_spec_id=None,
                    cooldown_seconds=None,
                    max_actions=None,
                    trigger_worker_recover=True,
                    trigger_worker_run_once=True,
                    run_once_non_blocking=True,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            app.state.runtime_remediation_policy_state["last_run_at"] = (
                datetime.now(UTC).replace(tzinfo=None).isoformat()
            )
            app.state.runtime_remediation_policy_state["last_error"] = str(exc)
        await asyncio.sleep(interval)


async def _container_health_loop(app: FastAPI) -> None:
    """Periodically check that containers for active deployments are still
    running and trigger recovery for any that have stopped unexpectedly."""
    services: ManagedOwnerServices = app.state.services
    interval = max(30.0, float(services.settings.owner_runtime_health_timeout_seconds))
    while True:
        try:
            await services.deployments.proactive_health_check()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("container health check loop failed")
        try:
            services.check_and_open_pending_snapshots()
        except Exception as exc:
            logger.warning("snapshot readiness check error: %s", exc)
        await asyncio.sleep(interval)


async def _retired_runtime_reaper_loop(app: FastAPI) -> None:
    services: ManagedOwnerServices = app.state.services
    interval = max(10.0, float(services.settings.owner_runtime_reaper_interval_seconds))
    while True:
        try:
            await _reap_pending_runtime_stops(services)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("reaper loop error: %s", exc)
        await asyncio.sleep(interval)


async def _pending_capacity_retry_loop(app: FastAPI) -> None:
    services: ManagedOwnerServices = app.state.services
    interval = max(10.0, float(services.settings.owner_pending_capacity_retry_interval_seconds))
    while True:
        try:
            await _retry_pending_capacity(services)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("pending_capacity retry loop error: %s", exc)
        await asyncio.sleep(interval)


async def _claim_expiry_sweeper_loop(app: FastAPI) -> None:
    """Periodically release evaluation task claims that have expired.

    Without this, if a validator crashes mid-evaluation its claimed tasks
    stay stuck until another validator happens to call claim_tasks() for
    the same run+family.
    """
    from sqlalchemy import update
    from shared.common.models import TaskEvaluation
    from control_plane.owner_api._helpers import utcnow

    services: ManagedOwnerServices = app.state.services
    interval = max(30.0, float(services.settings.task_claim_timeout_seconds) / 4)
    while True:
        try:
            with services.db.sessionmaker() as session:
                now = utcnow()
                result = session.execute(
                    update(TaskEvaluation)
                    .where(TaskEvaluation.status == "claimed")
                    .where(TaskEvaluation.claim_expires_at <= now)
                    .values(
                        status="pending",
                        claimed_by_validator=None,
                        claimed_at=None,
                        claim_expires_at=None,
                        updated_at=now,
                    )
                )
                released = result.rowcount
                session.commit()
                if released > 0:
                    logger.info("claim sweeper: released %d expired claims", released)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("claim expiry sweeper failed")
        await asyncio.sleep(interval)


# ---------------------------------------------------------------------------
# Ledger-only role (validator-local tool-call attestation sink)
# ---------------------------------------------------------------------------

# Resolved once at import so router registration (module scope) can gate on it.
_OWNER_API_ROLE = os.getenv("EIREL_OWNER_API_ROLE", "full").strip().lower()
_LEDGER_ROLE = _OWNER_API_ROLE == "ledger"


@dataclass
class _LedgerServices:
    """Minimal ``app.state.services`` stand-in for the ledger role — the only
    attributes the tool-call ledger + eval-feedback handlers touch are ``db``
    and ``settings``. Avoids constructing the full ManagedOwnerServices (runtime
    manager, scheduler, fee verifier) which a validator must not run."""

    db: Database
    settings: object


async def _ledger_read_auth(request: Request) -> str:
    """Read-auth for the ledger role. The validator reads its OWN local sink, so
    instead of the metagraph ``validator_dependency`` (which needs chain access)
    we accept a shared bearer token. When no token is configured (dev), allow."""
    expected = (os.getenv("EIREL_LOCAL_LEDGER_TOKEN") or os.getenv("EIREL_TOOL_LEDGER_TOKEN") or "").strip()
    if not expected:
        return "local-ledger"
    header = request.headers.get("Authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if token != expected:
        raise HTTPException(status_code=401, detail="invalid local ledger token")
    return "local-ledger"


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.owner_api_role == "ledger":
        # Stripped startup: just the DB (small local store — SQLite ok). No
        # runtime manager, no scheduler loops, no chain. create_all() gives the
        # current schema directly, so the heavy production migration set is
        # skipped.
        db = Database(settings.database_url)
        db.create_all()
        app.state.services = _LedgerServices(db=db, settings=settings)
        logger.info(
            "owner-api LEDGER role: tool-call attestation sink only (db=%s)",
            settings.database_url,
        )
        yield
        db.engine.dispose()
        return
    db = Database(settings.database_url)
    db.create_all()
    run_migrations(db.engine)
    logger.info(
        "owner-api startup: backend=%s, database_url=%s, redis_url=%s, "
        "provider_proxy_url=%s, web_search_tool_url=%s, "
        "sandbox_tool_url=%s, "
        "namespace=%s, system_namespace=%s, control_plane_namespace=%s",
        settings.owner_runtime_backend,
        settings.database_url,
        settings.redis_url,
        settings.provider_proxy_url,
        settings.web_search_tool_service_url,
        settings.sandbox_tool_service_url,
        settings.owner_runtime_namespace,
        settings.owner_runtime_system_namespace,
        settings.owner_runtime_control_plane_namespace,
    )
    if settings.owner_runtime_backend == "kubernetes":
        backend = KubernetesMinerRuntimeManager(
            kubeconfig_path=settings.owner_kubeconfig_path or None,
            namespace=settings.owner_runtime_namespace,
            system_namespace=settings.owner_runtime_system_namespace,
            control_plane_namespace=settings.owner_runtime_control_plane_namespace,
            runtime_image=settings.owner_runtime_image,
            shared_secret_name=settings.owner_runtime_shared_secret_name,
            service_domain=settings.owner_runtime_service_domain,
            health_timeout_seconds=settings.owner_runtime_health_timeout_seconds,
            probe_period_seconds=settings.owner_runtime_probe_period_seconds,
        )
    elif settings.owner_runtime_backend == "baremetal":
        from infra.miner_runtime.baremetal_runtime_manager import BaremetalDockerMinerRuntimeManager

        backend = BaremetalDockerMinerRuntimeManager(
            inventory_path=settings.owner_baremetal_inventory_path,
            docker_binary=settings.owner_docker_binary_path,
            runtime_image=settings.owner_miner_runtime_image,
            sdk_root=settings.owner_sdk_repo_root,
            work_root=settings.owner_runtime_work_root,
            health_timeout_seconds=settings.owner_runtime_health_timeout_seconds,
            storage_root=settings.owner_baremetal_storage_root,
            provider_proxy_url_override=settings.owner_baremetal_provider_proxy_url,
        )
    else:
        backend = DockerMinerRuntimeManager(
            docker_binary=settings.owner_docker_binary_path,
            runtime_image=settings.owner_miner_runtime_image,
            sdk_root=settings.owner_sdk_repo_root,
            work_root=settings.owner_runtime_work_root,
            endpoint_host=settings.owner_runtime_endpoint_host,
            bind_host=settings.owner_runtime_bind_host,
            health_timeout_seconds=settings.owner_runtime_health_timeout_seconds,
            docker_network=settings.owner_runtime_docker_network or None,
        )
    logger.info("trace store backend=%s", settings.trace_store_backend)
    app.state.replay_protector = create_replay_protector(settings.redis_url)
    if not settings.redis_url:
        if settings.launch_mode == "production":
            raise RuntimeError(
                "REDIS_URL is required in production for replay protection. "
                "Set REDIS_URL or change LAUNCH_MODE."
            )
        logger.warning(
            "REDIS_URL not set — using in-memory replay protection (dev only)"
        )
    app.state.submission_rate_limiter = SlidingWindowRateLimiter(
        max_requests=settings.submission_rate_limit_requests,
        window_seconds=settings.submission_rate_limit_window_seconds,
    )
    # Resolve owner hotkey SS58 from the wallet files. Required for
    # /v1/admin/* endpoints (require_owner_signature verifies against this).
    if settings.owner_wallet_name and settings.owner_hotkey_name:
        try:
            import bittensor as bt
            wallet = bt.Wallet(
                name=settings.owner_wallet_name,
                hotkey=settings.owner_hotkey_name,
            )
            settings.owner_hotkey_ss58 = wallet.hotkey.ss58_address
            logger.info("owner hotkey: %s", settings.owner_hotkey_ss58)
        except Exception as exc:
            logger.warning(
                "could not resolve owner wallet %s/%s: %s — admin endpoints will return 503",
                settings.owner_wallet_name, settings.owner_hotkey_name, exc,
            )
    else:
        logger.warning(
            "EIREL_OWNER_WALLET_NAME / EIREL_OWNER_HOTKEY_NAME not set — "
            "admin endpoints will return 503"
        )
    app.state.artifact_store = create_artifact_store(settings)
    app.state.services = ManagedOwnerServices(
        db=db,
        settings=settings,
        runtime_manager=ManagedDeploymentRuntimeManager(backend=backend),
        artifact_store=app.state.artifact_store,
        top_k_per_group=3,
    )
    if settings.submission_treasury_address:
        from control_plane.owner_api.fee_verifier import FeeVerifier

        app.state.services._fee_verifier = FeeVerifier(
            network=settings.bittensor_network,
            treasury_address=settings.submission_treasury_address,
            fee_tao=settings.submission_fee_tao,
        )
        # One-shot audit log so operators have a record of which chain
        # the fee verifier is bound to. A miner who pays on a different
        # network will hit "extrinsic not found on chain" — knowing the
        # operator's bound network from this line lets them debug
        # without having to read source. Goes through ``print`` (and is
        # also emitted via ``logger`` for environments that capture it)
        # because uvicorn's lifespan-time logger reconfig sometimes
        # eats lifespan-emitted log records before any handler attaches.
        _audit_msg = (
            f"fee_verifier: bound to network={settings.bittensor_network} "
            f"treasury={settings.submission_treasury_address} "
            f"fee_tao={settings.submission_fee_tao:.4f}"
        )
        print(_audit_msg, flush=True)
        logger.warning(_audit_msg)
    app.state.execution_worker_client_factory = None
    app.state.runtime_remediation_policy_state = {
        "enabled": bool(settings.workflow_runtime_auto_remediation_enabled),
        "interval_seconds": float(settings.workflow_runtime_auto_remediation_interval_seconds),
        "cooldown_seconds": int(settings.workflow_runtime_auto_remediation_cooldown_seconds),
        "max_actions": int(settings.workflow_runtime_auto_remediation_max_actions),
        "requeue_limit": int(settings.workflow_runtime_auto_remediation_requeue_limit),
        "escalation_window_seconds": int(
            settings.workflow_runtime_auto_remediation_escalation_window_seconds
        ),
        "worker_failure_backoff_seconds": int(
            settings.workflow_runtime_auto_remediation_worker_failure_backoff_seconds
        ),
        "last_run_at": None,
        "last_error": None,
        "last_dry_run": None,
        "last_applied_count": 0,
        "worker_action_failure_count": 0,
        "last_worker_action_failure": None,
        "last_worker_action_failure_at": None,
        "next_worker_action_retry_at": None,
        "worker_action_backoff_active": False,
        "active_suppression_count": 0,
        "total_runs": 0,
        "total_applied_count": 0,
        "last_result": None,
    }
    # In decentralized execution the OWNER no longer manages miner runtimes —
    # validators run submissions on their own clusters. An owner-api in that
    # mode serves registry/roster/claim/archive but must NOT run the runtime
    # reconcile/health/reaper loops (they would demote deployments it isn't
    # actually hosting). Gated off by default so the owner-hosted path is
    # byte-for-byte unchanged.
    _disable_runtime_mgmt = os.getenv(
        "EIREL_OWNER_DISABLE_RUNTIME_RECONCILE", ""
    ).strip().lower() in ("1", "true", "yes", "on")
    loop_tasks: list[asyncio.Task] = []
    if _disable_runtime_mgmt:
        logger.warning(
            "EIREL_OWNER_DISABLE_RUNTIME_RECONCILE set — skipping runtime "
            "node inventory, reconcile, and the runtime management loops "
            "(decentralized-execution owner-api: registry/roster/claim only)"
        )
    else:
        await app.state.services.refresh_runtime_node_inventory()
        await app.state.services.reconcile_all_active_deployments()
        loop_tasks = [
            asyncio.create_task(_runtime_capacity_refresh_loop(app)),
            asyncio.create_task(_runtime_remediation_loop(app)),
            asyncio.create_task(_claim_expiry_sweeper_loop(app)),
            asyncio.create_task(_container_health_loop(app)),
            asyncio.create_task(_retired_runtime_reaper_loop(app)),
            asyncio.create_task(_pending_capacity_retry_loop(app)),
        ]
    yield
    for task in loop_tasks:
        task.cancel()
    for task in loop_tasks:
        try:
            await asyncio.wait_for(task, timeout=5.0)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass
    await app.state.replay_protector.close()
    app.state.services.db.engine.dispose()
    logger.info("database engine disposed")


# ---------------------------------------------------------------------------
# App construction
# ---------------------------------------------------------------------------

app = FastAPI(title="owner-api", lifespan=lifespan)
app.add_middleware(RawBodyCaptureMiddleware)
app.add_middleware(RequestIdMiddleware)

# CORS for the public dashboard endpoints. Non-browser callers (validators,
# orchestrator, internal service callers) do not care; this exists solely so
# the leaderboard UI can call /api/v1/dashboard/* from a browser. Defaults to
# "*" for dev convenience; set EIREL_CORS_ALLOW_ORIGINS="https://leaderboard.example,..."
# in prod to pin it.
_cors_origins_raw = os.getenv("EIREL_CORS_ALLOW_ORIGINS", "*").strip()
_cors_origins = (
    ["*"] if _cors_origins_raw == "*"
    else [o.strip() for o in _cors_origins_raw.split(",") if o.strip()]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

if _LEDGER_ROLE:
    # Validator-local sink: only the tool-call attestation ledger + a trivial
    # healthz. Read-auth is the local bearer token, not the metagraph dependency.
    from control_plane.owner_api.dependencies import validator_dependency

    @app.get("/healthz")
    async def _ledger_healthz() -> dict[str, str]:
        return {"status": "ok", "role": "ledger"}

    app.include_router(internal_eval.router)
    app.dependency_overrides[validator_dependency] = _ledger_read_auth
else:
    app.include_router(health.router)
    app.include_router(submissions.router)
    app.include_router(deployments.router)
    app.include_router(runs.router)
    app.include_router(scoring.router)
    app.include_router(evaluation_tasks.router)
    app.include_router(serving.router)
    app.include_router(workflows.router)
    app.include_router(operator.router)
    app.include_router(runtime.router)
    app.include_router(validators.router)
    app.include_router(internal.router)
    app.include_router(internal_eval.router)
    app.include_router(checkpoints.router)
    app.include_router(roster.router)
    app.include_router(dashboard.router)

    from control_plane.owner_api.routers import admin as admin_router
    app.include_router(admin_router.router)


def main() -> None:
    uvicorn.run("control_plane.owner_api.app:app", host="0.0.0.0", port=8000, reload=False)
