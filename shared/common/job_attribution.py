"""Per-job cost attribution: the stable job tag + the headers stamped onto a
miner invocation so the provider-proxy/tool services attribute and authorize the
miner's LLM/tool spend.

Today only owner-api (``routers/runtime.py``) builds these, because it is the
sole thing that invokes miners. In decentralized execution the *validator*
invokes miners directly through its own provider-proxy, so it must stamp the
identical tag + token. This module is the single source of that logic, imported
by both sides — drift here would mean a validator's proxy can't attribute the
cost it just paid for.

The per-job ``X-Eirel-Job-Token`` is an HMAC the miner forwards but never can
forge (it doesn't hold the signing key), so it can only authenticate as its own
job. The per-run budget header (``X-Eirel-Run-Budget-Usd``) is NOT stamped here —
the miner SDK sets it from the pod's ``EIREL_RUN_BUDGET_USD`` env (injected by
the runtime manager), not by the invoker.
"""
from __future__ import annotations

from shared.common.job_token import generate_job_token


def build_cost_tag(deployment_id: str, *, turn_id: str = "", task_id: str = "") -> str:
    """Stable per-task provider-proxy job_id.

    Prefers ``turn_id`` (slim contract), then ``task_id`` (legacy), else falls
    back to a deployment-sticky tag for requests that carry neither. Identical
    to owner-api's historical ``_build_cost_tag``.
    """
    tag = (str(turn_id).strip() or str(task_id).strip())
    if tag:
        return f"task-eval={tag};deployment={deployment_id}"
    return f"miner-{deployment_id}"


def job_request_headers(*, cost_tag: str, signing_key: str) -> dict[str, str]:
    """Headers to stamp on a miner invocation: the job id and (when a signing
    key is configured) the per-job HMAC token the tool services verify."""
    if not cost_tag:
        return {}
    headers = {"X-Eirel-Job-Id": cost_tag}
    if signing_key:
        headers["X-Eirel-Job-Token"] = generate_job_token(signing_key, cost_tag)
    return headers
