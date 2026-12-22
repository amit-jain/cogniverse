"""A runtime worker keeps answering liveness through its first LM-backed turns
and while nothing reads its log output.

Boots the image's own command with two uvicorn workers against the test Vespa
and Redis, the LM resolved from Modal and the encoders from the cluster, and
polls ``GET /health/live`` with the e2e suite's loop probe while each worker
serves its first gateway dispatch beside a profile delete, or its first
deep-research turn whose RLM budget expires. A worker's first LM call imports
LiteLLM and the OpenAI client's resources unless startup already did; while
they build their pydantic models the serving loop waits for the interpreter.

A container runtime copies a pod's output from a pipe to a log file. When that
copy stalls on the node's disk, the pipe fills and every write to it waits; a
worker whose loop wrote its log records itself answered nothing until the pipe
drained.
"""

from __future__ import annotations

import fcntl
import http.client
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from cogniverse_core.agents.rlm_options import RLMOptions
from tests.e2e.loop_probe import LoopProbe, assert_loop_served
from tests.runtime.integration.test_runtime_worker_admin_state import (
    _close,
    _pinned,
    _profile_body,
    _request,
    _tenant,
)
from tests.runtime.integration.test_runtime_worker_processes import (
    _runtime,
    _serving,
)

pytestmark = pytest.mark.integration

SERVICES = ("gliner", "vllm_omni_embed")
PROFILE = "video_embeddinggemma2_sv_chunk_30s"
QUERY = "search for animal videos"
RESEARCH_QUERY = "What visual patterns appear in outdoor activity videos?"
RLM_TIMEOUT_SECONDS = next(
    constraint.ge
    for constraint in RLMOptions.model_fields["timeout_seconds"].metadata
    if hasattr(constraint, "ge")
)
LOG_STALL_S = 2.0
"""How long the log reader stalls: a poll held for it takes over ten times the
probe's bound."""
POLL_ACCESS_LINE = '"GET /health/live HTTP/1.1" 200'


class _LogPipe:
    """The runtime's output as a one-page pipe a thread copies into ``log``.

    ``stall`` stops the copy and fills the pipe, as a container runtime's log
    reader leaves it while the node's disk stalls: every write to it waits
    until ``resume``.
    """

    def __init__(self, log: Path) -> None:
        self._log = log
        self._read_fd, self.write_fd = os.pipe()
        fcntl.fcntl(self.write_fd, fcntl.F_SETPIPE_SZ, os.sysconf("SC_PAGE_SIZE"))
        self._reading = threading.Event()
        self._reading.set()
        self._parked = threading.Event()
        self._copier = threading.Thread(target=self._copy, daemon=True)

    def __enter__(self) -> "_LogPipe":
        self._copier.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._reading.set()
        os.close(self.write_fd)
        self._copier.join(timeout=30)
        os.close(self._read_fd)

    def _copy(self) -> None:
        with self._log.open("ab") as out:
            while True:
                if not self._reading.is_set():
                    self._parked.set()
                    self._reading.wait()
                chunk = os.read(self._read_fd, 1 << 16)
                if not chunk:
                    return
                out.write(chunk)
                out.flush()

    def _fill(self) -> None:
        # A second opening of the pipe, non-blocking: the runtime's descriptor
        # shares the first opening's flags and must keep blocking.
        writer = os.open(f"/proc/self/fd/{self.write_fd}", os.O_WRONLY | os.O_NONBLOCK)
        try:
            while True:
                os.write(writer, b"\n")
        except BlockingIOError:
            return
        finally:
            os.close(writer)

    def stall(self) -> None:
        self._parked.clear()
        self._reading.clear()
        # A copy waiting inside a read takes what the first fill writes before
        # it stops; the second fill tops the pipe up once it has.
        self._fill()
        assert self._parked.wait(timeout=10), "the log copy did not stop"
        self._fill()

    def resume(self) -> None:
        self._reading.set()


@pytest.fixture
def runtime(
    tmp_path,
    workflow_state_redis_url,
    vespa_instance,
    ensure_served_llms,
    remote_inference,
    semantic_embedder_env,
):
    """A fresh two-worker runtime: no worker has made an LM call yet."""
    endpoints = {service: remote_inference.resolve(service) for service in SERVICES}
    env = {
        "INFERENCE_SERVICE_URLS": json.dumps(
            {service: endpoint.base_url for service, endpoint in endpoints.items()}
        ),
    }
    with _runtime(
        tmp_path,
        workflow_state_redis_url,
        extra_env=env,
        embedder_env=semantic_embedder_env,
    ) as (
        process,
        log,
        port,
    ):
        workers = _serving(process, log)
        runtime = SimpleNamespace(process=process, log=log, port=port, workers=workers)
        tenant = _tenant("loop")
        pinned = _pinned(runtime, 1)
        try:
            created = _request(
                pinned[workers[0]][0],
                "POST",
                "/admin/profiles",
                dict(
                    _profile_body(tenant, PROFILE),
                    embedding_model=endpoints["vllm_omni_embed"].model_id,
                    deploy_schema=True,
                ),
            )
        finally:
            _close(pinned)
        assert created[0] == 201, created
        runtime.tenant = tenant
        yield runtime


def _gateway(connection, tenant: str):
    return _request(
        connection,
        "POST",
        "/agents/gateway_agent/process",
        {
            "agent_name": "gateway_agent",
            "query": QUERY,
            "context": {"tenant_id": tenant},
            "top_k": 3,
        },
    )


def _research(connection, tenant: str):
    return _request(
        connection,
        "POST",
        "/agents/deep_research_agent/process",
        {
            "agent_name": "deep_research_agent",
            "query": RESEARCH_QUERY,
            "context": {"tenant_id": tenant, "max_iterations": 1},
            "rlm": {
                "enabled": True,
                "timeout_seconds": RLM_TIMEOUT_SECONDS,
                "cache": False,
            },
        },
    )


def test_each_workers_first_gateway_dispatch_beside_a_profile_delete_keeps_liveness(
    runtime,
):
    deleted_tenant = _tenant("loopdel")
    pinned = _pinned(runtime, 2)
    try:
        created = _request(
            pinned[runtime.workers[0]][1],
            "POST",
            "/admin/profiles",
            dict(_profile_body(deleted_tenant, "deleted_profile"), deploy_schema=True),
        )
    finally:
        _close(pinned)
    pinned = _pinned(runtime, 2)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            probe = LoopProbe(base_url=f"http://127.0.0.1:{runtime.port}")
            probe.__enter__()
            dispatched = [
                pool.submit(_gateway, pinned[pid][0], runtime.tenant)
                for pid in runtime.workers
            ]
            deleted = pool.submit(
                _request,
                pinned[runtime.workers[0]][1],
                "DELETE",
                f"/admin/profiles/deleted_profile?tenant_id={deleted_tenant}"
                "&delete_schema=true",
            )
            answers = [future.result() for future in dispatched]
            deleted = deleted.result()
            served = probe.stop()
    finally:
        _close(pinned)

    assert created[0] == 201, created
    assert deleted[0] == 200, deleted
    assert (deleted[1]["profile_name"], deleted[1]["schema_deleted"]) == (
        "deleted_profile",
        True,
    )
    assert [
        (status, body.get("status"), body.get("gateway", {}).get("routed_to"))
        for status, body in answers
    ] == [(200, "success", "search_agent")] * len(runtime.workers), answers
    assert_loop_served(served)


def test_each_workers_first_rlm_turn_whose_budget_expires_keeps_liveness(runtime):
    pinned = _pinned(runtime, 1)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            probe = LoopProbe(base_url=f"http://127.0.0.1:{runtime.port}")
            probe.__enter__()
            turns = [
                pool.submit(_research, pinned[pid][0], runtime.tenant)
                for pid in runtime.workers
            ]
            answers = [future.result() for future in turns]
            served = probe.stop()
    finally:
        _close(pinned)

    assert [
        (status, body.get("status"), body.get("agent")) for status, body in answers
    ] == [(200, "success", "deep_research_agent")] * len(runtime.workers), answers
    assert [
        body["result"]["rlm_telemetry"]["rlm_attempted"] for _, body in answers
    ] == [True] * len(runtime.workers)
    assert_loop_served(served)


def test_workers_answer_liveness_beside_a_profile_delete_while_their_log_output_waits(
    tmp_path, workflow_state_redis_url, vespa_instance, semantic_embedder_env
):
    tenant = _tenant("logstall")
    delete_path = (
        f"/admin/profiles/deleted_profile?tenant_id={tenant}&delete_schema=true"
    )
    log = tmp_path / "runtime.log"
    with (
        _LogPipe(log) as pipe,
        _runtime(
            tmp_path,
            workflow_state_redis_url,
            embedder_env=semantic_embedder_env,
            stdout=pipe.write_fd,
        ) as (process, _, port),
    ):
        _serving(process, log)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
        try:
            created = _request(
                connection,
                "POST",
                "/admin/profiles",
                dict(_profile_body(tenant, "deleted_profile"), deploy_schema=True),
            )
            with ThreadPoolExecutor(max_workers=1) as pool:
                probe = LoopProbe(base_url=f"http://127.0.0.1:{port}")
                probe.__enter__()
                pipe.stall()
                try:
                    deleted = pool.submit(_request, connection, "DELETE", delete_path)
                    time.sleep(LOG_STALL_S)
                finally:
                    pipe.resume()
                deleted = deleted.result()
                served = probe.stop()
        finally:
            connection.close()
    written = log.read_text()

    assert created[0] == 201, created
    assert deleted[0] == 200, deleted
    assert (
        deleted[1]["profile_name"],
        deleted[1]["tenant_id"],
        deleted[1]["schema_deleted"],
    ) == ("deleted_profile", tenant, True)
    assert_loop_served(served)
    # Every record logged while the pipe was full reaches the log once it
    # drains: one access line per poll, and the delete's own.
    assert written.count(POLL_ACCESS_LINE) == len(served.samples), served.samples
    assert written.count(f'"DELETE {delete_path} HTTP/1.1" 200') == 1
