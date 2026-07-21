"""Tests for the shared per-job cost-attribution helper.

The property that matters: the owner (routers/runtime.py) and the
decentralized-exec validator derive the SAME tag + token for the same job, so a
validator's own provider-proxy can attribute the spend it just paid for.
"""
from __future__ import annotations

from shared.common.job_attribution import build_cost_tag, job_request_headers
from shared.common.job_token import generate_job_token


def test_build_cost_tag_prefers_turn_then_task():
    assert build_cost_tag("dep-1", turn_id="t-9") == "task-eval=t-9;deployment=dep-1"
    assert build_cost_tag("dep-1", task_id="task-9") == "task-eval=task-9;deployment=dep-1"
    # turn_id wins when both present
    assert build_cost_tag("dep-1", turn_id="t-9", task_id="task-9") == "task-eval=t-9;deployment=dep-1"
    # neither → deployment-sticky fallback
    assert build_cost_tag("dep-1") == "miner-dep-1"


def test_job_request_headers_match_manual_mint():
    key = "validator-local-signing-key"
    tag = build_cost_tag("dep-1", turn_id="t-9")
    headers = job_request_headers(cost_tag=tag, signing_key=key)
    assert headers["X-Eirel-Job-Id"] == tag
    # The token equals what a verifier (proxy/tool) computes for the same tag.
    assert headers["X-Eirel-Job-Token"] == generate_job_token(key, tag)


def test_job_request_headers_no_token_without_key():
    headers = job_request_headers(cost_tag="task-eval=t;deployment=d", signing_key="")
    assert headers == {"X-Eirel-Job-Id": "task-eval=t;deployment=d"}
    assert "X-Eirel-Job-Token" not in headers


def test_job_request_headers_empty_tag():
    assert job_request_headers(cost_tag="", signing_key="k") == {}
