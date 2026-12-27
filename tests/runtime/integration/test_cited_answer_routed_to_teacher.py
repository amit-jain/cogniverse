"""The dispatcher's answer writer reaches the teacher through the router.

The path is real from ``AgentDispatcher._cited_answer`` down: the writer
agent, its routed LM, and the shipped Envoy -> vLLM Semantic Router -> stub
backends stack. The stubs record what each received, so every assertion reads
which backend the writer's request reached and what it carried.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import uuid
from dataclasses import replace

import pytest

from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SemanticRouterConfig
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from tests.foundation.integration.conftest import (
    semantic_router_stack as semantic_router_stack,
)
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.shipped_agents import SHIPPED_WRITER, shipped_endpoint

pytestmark = pytest.mark.integration

TENANT = "answers:production"


def _docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=60, check=True
    ).stdout


def _received(stack, container: str, fragment: str) -> list[dict]:
    """The requests ``container`` recorded whose prompt holds ``fragment``."""
    records = json.loads(
        _docker(
            "exec",
            stack[container],
            "python",
            "-c",
            "import urllib.request; print(urllib.request.urlopen("
            "'http://127.0.0.1:8000/requests').read().decode())",
        )
    )["requests"]
    return [record for record in records if fragment in record["prompt"]]


@pytest.fixture
def telemetry_off():
    from cogniverse_foundation.telemetry import manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.manager import (
        TelemetryConfig,
        TelemetryManager,
    )

    installed = None
    if telemetry_manager_module._telemetry_manager is None:
        installed = TelemetryManager(TelemetryConfig(enabled=False))
        telemetry_manager_module._telemetry_manager = installed
    yield
    if (
        installed is not None
        and telemetry_manager_module._telemetry_manager is installed
    ):
        telemetry_manager_module._telemetry_manager = None


@pytest.fixture
def dispatcher(semantic_router_stack, telemetry_off):
    manager = ConfigManager(store=InMemoryConfigStore())
    manager.set_system_config(
        replace(
            manager.get_system_config(),
            semantic_router=SemanticRouterConfig(
                enabled=True,
                semantic_router_url=semantic_router_stack["base_url"],
            ),
        )
    )
    return AgentDispatcher(
        agent_registry=AgentRegistry(tenant_id=TENANT, config_manager=manager),
        config_manager=manager,
        schema_loader=None,
    )


def _hit(marker: str) -> dict:
    return {
        "source": "document",
        "document_id": f"doc-{marker}",
        "title": f"Gate log {marker}",
        "content_preview": f"The north gate {marker} was repaired on Tuesday.",
    }


async def test_the_writer_sends_the_request_and_its_items_to_the_teacher(
    dispatcher, semantic_router_stack
):
    marker = uuid.uuid4().hex
    query = f"when was the north gate {marker} repaired"

    written = await dispatcher._cited_answer(
        query, [_hit(marker)], TENANT, None, "", shipped_endpoint(SHIPPED_WRITER)
    )

    # The stub reflects what it was sent rather than writing an answer.
    assert written == {
        "status": "unavailable",
        "reason": "the writer answered outside its schema",
    }
    teacher = _received(semantic_router_stack, "teacher_container", query)
    assert {record["model"] for record in teacher} == {"pro-reasoning"}
    assert [
        f"[1] document: Gate log {marker} - The north gate {marker} was "
        "repaired on Tuesday." in record["prompt"]
        for record in teacher
    ] == [True] * len(teacher)
    assert _received(semantic_router_stack, "stub_container", marker) == []


async def test_concurrent_answers_each_carry_only_their_own_items(
    dispatcher, semantic_router_stack
):
    markers = [uuid.uuid4().hex for _ in range(8)]
    queries = [f"when was the north gate {marker} repaired" for marker in markers]

    replies = await asyncio.gather(
        *(
            dispatcher._cited_answer(
                query,
                [_hit(marker)],
                TENANT,
                None,
                "",
                shipped_endpoint(SHIPPED_WRITER),
            )
            for query, marker in zip(queries, markers)
        )
    )

    assert replies == [
        {"status": "unavailable", "reason": "the writer answered outside its schema"}
    ] * len(markers)
    for marker in markers:
        mine = _received(semantic_router_stack, "teacher_container", marker)
        assert {record["model"] for record in mine} == {"pro-reasoning"}
        assert [
            other
            for record in mine
            for other in markers
            if other != marker and other in record["prompt"]
        ] == []
        assert _received(semantic_router_stack, "stub_container", marker) == []


@pytest.fixture
def teacher_down(semantic_router_stack):
    _docker("stop", "-t", "1", semantic_router_stack["teacher_container"])
    yield semantic_router_stack
    _docker("start", semantic_router_stack["teacher_container"])


async def test_a_teacher_that_is_down_leaves_the_hits_and_names_the_failure(
    dispatcher, teacher_down
):
    marker = uuid.uuid4().hex
    query = f"when was the north gate {marker} repaired"

    written = await dispatcher._cited_answer(
        query, [_hit(marker)], TENANT, None, "", shipped_endpoint(SHIPPED_WRITER)
    )

    assert written == {
        "status": "unavailable",
        "reason": (
            "UpstreamUnavailable: the model endpoint did not answer: "
            f"tenant={TENANT} tier=default routed_model=openai/cogniverse-answer "
            "status=503 router_code=None "
            f"endpoint={teacher_down['base_url']} deadline_s=30.00"
        ),
    }
    assert _received(teacher_down, "stub_container", marker) == []
