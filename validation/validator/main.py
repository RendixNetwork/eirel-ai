from __future__ import annotations

import asyncio
import logging
import os
from datetime import UTC, datetime

import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import Response
from pydantic import BaseModel, Field

from validation.validator.engine import run_distributed_benchmarks, run_validator_loop, run_weight_setting_loop
from validation.validator import metrics as _metrics
from validation.validator.consensus.gossip import sign_scores
from validation.validator.consensus.archive import ARCHIVE
from validation.validator.consensus.divergence import TRACKER, divergence_path, sign_divergence
from validation.validator.consensus.score_store import STORE, store_path
from shared.common.bittensor_signing import load_signer

logger = logging.getLogger(__name__)


class DistributedBenchmarkRequest(BaseModel):
    run_id: str | None = None
    family_id: str
    batch_size: int = Field(default=1, ge=1, le=40)
    max_parallel: int = Field(default=2, ge=1, le=20)
    rubric_version: str = "family_rubric_v2"
    judge_model: str = Field(default_factory=lambda: os.getenv("EIREL_EVAL_JUDGE_MODEL", "local-rubric-judge"))


_AUTO_LOOP_ENABLED = os.getenv("EIREL_VALIDATOR_AUTO_LOOP", "true").lower() not in ("0", "false", "no")


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

# Undo bittensor's ``LoggingMachine.before_enable_default`` side effect,
# which blanket-sets every non-bittensor logger to CRITICAL.  Without
# this the run_weight_setting_loop INFO/WARNING lines from engine.py
# are swallowed silently, leaving operators with no visibility into
# whether ``set_weights`` succeeded or got rate-limited.
#
# bittensor sets *child* loggers directly (not the parent), so setting
# ``validation`` to INFO wouldn't propagate — we have to walk every
# existing logger under our namespaces and reset it to NOTSET so it
# inherits from the root logger again.
_EIREL_NAMESPACES = ("validation.", "shared.", "eirel.", "control_plane.", "infra.")
for _name in list(logging.root.manager.loggerDict.keys()):
    if any(_name == ns[:-1] or _name.startswith(ns) for ns in _EIREL_NAMESPACES):
        logging.getLogger(_name).setLevel(logging.NOTSET)
# Force the root to INFO in case basicConfig was a no-op (it's a no-op
# when uvicorn preloads handlers before app import).
logging.getLogger().setLevel(logging.INFO)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Start evaluation and weight-setting background loops on startup."""
    # Restore persisted scores so a restarted validator still serves the scores
    # it gathered before the restart (the gossip endpoint reads STORE).
    try:
        STORE.load(store_path())
    except Exception:  # noqa: BLE001 — best-effort
        logger.warning("could not load persisted score store", exc_info=True)
    # Restore the shadow-mode divergence history so the gate window is a durable
    # record across restarts (and the endpoint reflects it immediately).
    try:
        TRACKER.load(divergence_path())
    except Exception:  # noqa: BLE001 — best-effort
        logger.warning("could not load persisted divergence tracker", exc_info=True)
    tasks: list[asyncio.Task] = []
    if _AUTO_LOOP_ENABLED:
        logger.info("validator auto-loop enabled — starting evaluation + weight-setting loops")
        tasks.append(asyncio.create_task(run_validator_loop()))
        tasks.append(asyncio.create_task(run_weight_setting_loop()))
    else:
        logger.info("validator auto-loop disabled (set EIREL_VALIDATOR_AUTO_LOOP=true to enable)")
    yield
    for task in tasks:
        task.cancel()
        try:
            await asyncio.wait_for(task, timeout=10.0)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass


app = FastAPI(title="validator-engine", lifespan=_lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> Response:
    stub = b"# TYPE eirel_validator_engine_up gauge\neirel_validator_engine_up 1\n"
    return Response(
        content=stub + generate_latest(_metrics.registry),
        media_type=CONTENT_TYPE_LATEST,
    )


_SIGNER = None


def _signer():
    """Cached validator signer — loaded once, reused for every signed payload."""
    global _SIGNER
    if _SIGNER is None:
        _SIGNER = load_signer(
            mnemonic=os.getenv("EIREL_VALIDATOR_MNEMONIC") or None,
            wallet_name=os.getenv("EIREL_VALIDATOR_WALLET_NAME") or None,
            hotkey_name=os.getenv("EIREL_VALIDATOR_HOTKEY_NAME") or None,
            wallet_path=os.getenv("EIREL_VALIDATOR_WALLET_PATH") or None,
        )
    return _SIGNER


@app.get("/v1/consensus/scores/{run_id}")
async def consensus_scores(run_id: str, family_id: str | None = None) -> dict:
    """Serve THIS validator's per-miner score map for ``run_id``, signed by its
    hotkey. Peers fetch this to aggregate; the signature + the on-chain axon
    identity are what let them trust it.

    Once the validator has finalized + committed the run, the DURABLE archived
    signed report is returned (a fixed signature whose hash matches the on-chain
    commitment) — so the served record is stable and survives restarts. Before
    that, it's signed live from the in-memory store. Empty scores are returned
    (signed) when this validator hasn't scored the run.
    """
    archived = ARCHIVE.read(run_id)
    if archived is not None:
        return archived
    fam = family_id
    if fam is None:
        fam = next((f for rid, f in STORE.runs() if rid == run_id), None)
        fam = fam or os.getenv("EIREL_FAMILY_ID", "general_chat")
    return sign_scores(
        _signer().keypair,
        run_id=run_id,
        family_id=fam,
        scores=STORE.score_map(run_id, fam),
        timestamp=datetime.now(UTC).isoformat(),
    )


@app.get("/v1/consensus/divergence")
async def consensus_divergence() -> dict:
    """THIS validator's hotkey-signed shadow-mode divergence summary — the
    provable gate evidence (running winner-agreement + rank correlation, plus
    the per-run records behind it) a peer/auditor checks before the network
    flips EIREL_WEIGHT_MODE to decentralized."""
    return sign_divergence(
        _signer().keypair,
        TRACKER,
        weight_mode=os.getenv("EIREL_WEIGHT_MODE", "owner"),
        timestamp=datetime.now(UTC).isoformat(),
    )


@app.post("/v1/distributed-benchmark-runs")
async def distributed_benchmark_runs(payload: DistributedBenchmarkRequest) -> dict:
    return await run_distributed_benchmarks(
        run_id=payload.run_id,
        family_id=payload.family_id,
        batch_size=payload.batch_size,
        max_parallel=payload.max_parallel,
        rubric_version=payload.rubric_version,
        judge_model=payload.judge_model,
    )


def main() -> None:
    uvicorn.run("validation.validator.main:app", host="0.0.0.0", port=8010, reload=False)
