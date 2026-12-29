"""A dispatched audio search runs on the tenant's audio profile and is
recorded on an ``AudioAnalysisAgent.process`` span.

Tenants hold EmbeddingGemma 2 audio windows in the real Vespa; the photo
search module's stand-in for ``vllm_omni_embed`` answers each query text with
the vector of the clip it names. No CLAP service is configured, so a search
that reached the CLAP profile would fail. Spans are read from a tracer that
keeps every finished span in memory.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from pathlib import Path

import pytest
import requests

from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.inference_service import (
    InferenceServiceUnavailableError,
)
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.span_contract import OP_SEARCH
from cogniverse_runtime.admin import tenant_manager
from tests.runtime.integration.test_dispatched_photo_search import (
    PHOTOS as CLIPS,
)
from tests.runtime.integration.test_dispatched_photo_search import (
    _closed_port,
    _dispatcher,
    _Omni,
    _vector,
    keep_spans,
    search_spans,
)
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
)

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "configs" / "schemas"
GEMMA_AUDIO = "audio_embeddinggemma2"
AUDIO_SPAN = "AudioAnalysisAgent.process"


def _feed_clips(shared_vespa, tenant: str, prefix: str) -> None:
    full = schema_full_name(GEMMA_AUDIO, tenant)
    for name in CLIPS:
        audio_id = f"{prefix}{name}"
        response = requests.post(
            f"http://localhost:{shared_vespa['http_port']}/document/v1/audio/"
            f"{full}/docid/{audio_id}_w0000",
            json={
                "fields": {
                    "audio_id": audio_id,
                    "audio_title": f"{name} recording",
                    "source_url": f"s3://corpus/audio/{audio_id}.wav",
                    "audio_transcript": f"This is the {name}.",
                    "audio_duration": 8.0,
                    "audio_language": "en",
                    "chunk_index": 0,
                    "chunk_count": 1,
                    "chunk_start": 0.0,
                    "chunk_end": 8.0,
                    "acoustic_embedding": {"values": _vector(name).tolist()},
                }
            },
            timeout=15,
        )
        assert response.status_code == 200, response.text[:300]


def _wait_for_clips(shared_vespa, schema: str, expected: int) -> None:
    deadline = time.monotonic() + 60
    count = None
    while time.monotonic() < deadline:
        answer = requests.get(
            f"http://localhost:{shared_vespa['http_port']}/search/",
            params={"yql": f"select * from {schema} where true", "hits": 0},
            timeout=15,
        ).json()
        count = answer["root"]["fields"]["totalCount"]
        if count == expected:
            return
        time.sleep(0.5)
    pytest.fail(f"{schema} holds {count} clips, expected {expected}")


@pytest.fixture(scope="module")
def stack(shared_vespa):
    """Three tenants: two with clips on EmbeddingGemma 2, and one with no
    audio at all."""
    suffix = uuid.uuid4().hex[:8]
    tenants = {
        "gemma": f"audiogemma{suffix}:unit",
        "other": f"audioother{suffix}:unit",
        "none": f"audionone{suffix}:unit",
    }
    omni = _Omni()
    config_manager = make_config_manager(
        shared_vespa, inference_service_urls={"vllm_omni_embed": omni.url}
    )
    held = (tenant_manager._config_manager, tenant_manager._schema_loader)
    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(FilesystemSchemaLoader(SCHEMAS_DIR))
    BackendRegistry._backend_instances.clear()
    try:
        for name, prefix in (("gemma", ""), ("other", "other_")):
            deploy_tenant_schema(
                shared_vespa,
                tenant_id=tenants[name],
                base_schema_name=GEMMA_AUDIO,
                config_manager=config_manager,
            )
            _feed_clips(shared_vespa, tenants[name], prefix)
            _wait_for_clips(
                shared_vespa, schema_full_name(GEMMA_AUDIO, tenants[name]), 3
            )
        yield {
            "tenants": tenants,
            "omni": omni,
            "dispatcher": _dispatcher(config_manager),
            "shared_vespa": shared_vespa,
        }
    finally:
        omni.close()
        tenant_manager._config_manager, tenant_manager._schema_loader = held
        BackendRegistry._backend_instances.clear()


@pytest.fixture
def spans(monkeypatch):
    # The manager is one per process: start from none so this test's is built.
    TelemetryManager.reset()
    yield keep_spans(monkeypatch)
    TelemetryManager.reset()


def _found(answer: dict) -> list[str]:
    return [result["audio_id"] for result in answer["results"]]


def _hits(answer: dict) -> list[tuple]:
    """A reply's hits as its span records them."""
    return [
        (result["audio_id"], result["relevance_score"], result["title"])
        for result in answer["results"]
    ]


def _span(tenant: str, query: str, answer: dict) -> dict:
    return {
        "tenant": tenant,
        "query": query,
        "operation": OP_SEARCH,
        "modality": "audio",
        "found": _hits(answer),
        "status": "UNSET",
    }


def test_an_audio_search_ranks_the_clip_it_describes_first_on_its_span(stack, spans):
    dispatcher, tenant = stack["dispatcher"], stack["tenants"]["gemma"]

    answer = asyncio.run(
        dispatcher._execute_audio_search_task("a red tram on a hill", tenant, 5)
    )

    assert {key: answer[key] for key in ("status", "agent", "message")} == {
        "status": "success",
        "agent": "audio_analysis_agent",
        "message": "Found 3 audio results for 'a red tram on a hill'",
    }
    assert _found(answer) == ["tram", "lighthouse", "orchard"]
    first = answer["results"][0]
    assert (first["audio_url"], first["title"]) == (
        "s3://corpus/audio/tram.wav",
        "tram recording",
    )
    assert search_spans(spans, AUDIO_SPAN) == [
        _span(tenant, "a red tram on a hill", answer)
    ]


def test_an_answer_reads_each_found_clip_as_audio_with_its_words(stack):
    dispatcher, tenant = stack["dispatcher"], stack["tenants"]["gemma"]
    query = "a red tram on a hill"

    async def read():
        found = await dispatcher._execute_audio_search_task(query, tenant, 5)
        return await dispatcher._resolve_answer_search_results(
            query, tenant, {"search_results": found["results"]}, top_k=5
        )

    assert [
        (hit["title"], hit["content_type"], hit["description"])
        for hit in asyncio.run(read()).hits
    ] == [
        (f"{name} recording", "audio", f"This is the {name}.")
        for name in ("tram", "lighthouse", "orchard")
    ]


def test_two_tenants_searched_together_each_get_their_own_clips_and_span(stack, spans):
    dispatcher, tenants = stack["dispatcher"], stack["tenants"]
    stack["omni"].gate = threading.Barrier(2, timeout=60)

    async def both():
        return await asyncio.gather(
            dispatcher._execute_audio_search_task(
                "a red tram on a hill", tenants["gemma"], 5
            ),
            dispatcher._execute_audio_search_task(
                "a lighthouse at dusk", tenants["other"], 5
            ),
        )

    try:
        gemma, other = asyncio.run(both())
    finally:
        stack["omni"].gate = None

    assert (_found(gemma), _found(other)) == (
        ["tram", "lighthouse", "orchard"],
        ["other_lighthouse", "other_tram", "other_orchard"],
    )
    assert search_spans(spans, AUDIO_SPAN) == sorted(
        (
            _span(tenants["gemma"], "a red tram on a hill", gemma),
            _span(tenants["other"], "a lighthouse at dusk", other),
        ),
        key=lambda span: span["tenant"],
    )


def test_a_tenant_without_audio_is_answered_with_none_and_no_span(stack, spans):
    tenant = stack["tenants"]["none"]

    answer = asyncio.run(
        stack["dispatcher"]._execute_audio_search_task(
            "a lighthouse at dusk", tenant, 5
        )
    )

    assert answer == {
        "status": "success",
        "agent": "audio_analysis_agent",
        "message": f"No audio content indexed for tenant '{tenant}'",
        "results_count": 0,
        "results": [],
    }
    assert search_spans(spans, AUDIO_SPAN) == []


def test_a_down_embedding_service_fails_the_search_and_its_span(stack, spans):
    down = f"http://127.0.0.1:{_closed_port()}"
    config_manager = make_config_manager(
        stack["shared_vespa"], inference_service_urls={"vllm_omni_embed": down}
    )
    BackendRegistry._backend_instances.clear()
    try:
        with pytest.raises(InferenceServiceUnavailableError) as failure:
            asyncio.run(
                _dispatcher(config_manager)._execute_audio_search_task(
                    "a lighthouse at dusk", stack["tenants"]["gemma"], 5
                )
            )
    finally:
        # The system config lives in the shared store: give it back the
        # stand-in's address for the module's other tests.
        make_config_manager(
            stack["shared_vespa"],
            inference_service_urls={"vllm_omni_embed": stack["omni"].url},
        )
        BackendRegistry._backend_instances.clear()

    assert str(failure.value).split(": ")[:2] == [
        f"vllm_omni_embed at {down} did not answer",
        "ConnectionError",
    ]
    assert search_spans(spans, AUDIO_SPAN) == [
        {
            "tenant": stack["tenants"]["gemma"],
            "query": None,
            "operation": None,
            "modality": None,
            "found": None,
            "status": "ERROR",
        }
    ]
