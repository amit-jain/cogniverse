"""Answer-agent grounding follows the tenant's servable profiles.

The dispatcher grounded every summary / detailed report in the system-level
``active_video_profile``, so a tenant that had ingested only documents was
grounded in a video profile it never deployed: zero hits, and an answer LLM
reporting that no content was provided. These tests drive the real dispatcher
against a real ConfigManager over a test-owned Vespa config store and pin which
profiles each tenant's grounding searches, what the envelope reports when there
is nothing to search, and that a backend outage stays distinguishable from it.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import http.server
import json
import os
import socket
import subprocess
import threading
import time
import uuid
from pathlib import Path

import dspy
import httpx
import pytest

from cogniverse_agents.search_agent import (
    ENSEMBLE_FUSION_RESERVE_S,
    QUERY_REWRITE_FAILED,
    QUERY_REWRITE_TIMED_OUT,
)
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_runtime.agent_dispatcher import (
    GROUNDING_NO_PROFILE_FOR_MODALITY,
    GROUNDING_SEARCH_TIMEOUT_KEY,
    GROUNDING_SEARCHED,
    GROUNDING_SEARCHED_DEGRADED,
    AgentDispatcher,
    AnswerGroundingUnavailable,
    GroundingPlan,
    dispatched_query_rewrite_budget_s,
)
from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.utils.memory_store import register_deployed_schema
from tests.utils.vespa_docker import VespaDockerManager
from tests.utils.vespa_test_helpers import TEXT_SERVICE, feed_text_documents

pytestmark = [pytest.mark.integration, pytest.mark.no_shared_vespa]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SHIPPED_BACKEND = json.loads((_REPO_ROOT / "configs" / "config.json").read_text())[
    "backend"
]
_SHIPPED_PROFILE_DATA = _SHIPPED_BACKEND["profiles"]

DOCUMENT_QUERY = "summarize the documents about robotics"
VIDEO_QUERY = "summarize the videos about robotics"

TENANT_DOCUMENTS = "grounding_documents"
TENANT_VIDEO = "grounding_video"
TENANT_BOTH = "grounding_both"


def _shipped_names_of_type(*types: str) -> list[str]:
    """Shipped profile names of these declared types, in servable order."""
    from cogniverse_synthetic.utils.profile_servability import PROFILE_TYPE_ORDER

    return [
        name
        for name, data in sorted(
            _SHIPPED_PROFILE_DATA.items(),
            key=lambda item: (
                PROFILE_TYPE_ORDER.get(
                    str(item[1].get("type") or "").lower(), len(PROFILE_TYPE_ORDER)
                ),
                item[0],
            ),
        )
        if str(data.get("type") or "").lower() in types
    ]


DOCUMENT_PROFILES = _shipped_names_of_type("document")
VIDEO_PROFILES = _shipped_names_of_type("video")
DOCUMENT_MODALITY_PROFILES = _shipped_names_of_type("document", "wiki")
ALL_EMBEDDING_SERVICES = {
    service: "http://inference.invalid"
    for data in _SHIPPED_PROFILE_DATA.values()
    for service in [(data.get("inference_services") or {}).get("embedding")]
    if service
}


def _profile(name: str) -> BackendProfileConfig:
    return BackendProfileConfig.from_dict(name, _SHIPPED_PROFILE_DATA[name])


@pytest.fixture(scope="module")
def grounding_vespa():
    """A Vespa container this module owns, so it may be paused safely."""
    from cogniverse_vespa.metadata_schemas import (
        create_config_metadata_schema,
        create_organization_metadata_schema,
        create_tenant_metadata_schema,
    )
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager
    from tests.conftest import _shared_vespa_application_package
    from tests.utils.vllm_sidecar import OWNER_LABEL

    manager = VespaDockerManager()
    info = manager.start_container(f"grounding-{uuid.uuid4().hex}")
    try:
        manager.wait_for_config_ready(info)
        owner = subprocess.check_output(
            [
                "docker",
                "inspect",
                "-f",
                '{{ index .Config.Labels "' + OWNER_LABEL + '" }}',
                info["container_name"],
            ],
            text=True,
        ).strip()
        assert owner == str(os.getpid())
        package = _shared_vespa_application_package(
            [
                create_config_metadata_schema(),
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
            ]
        )
        VespaSchemaManager(
            backend_endpoint="http://localhost", backend_port=info["config_port"]
        )._deploy_package(lambda: package)
        manager.wait_for_application_ready(info)
        yield info
    finally:
        subprocess.run(
            ["docker", "unpause", info["container_name"]], capture_output=True
        )
        manager.stop_container(info)


def _build_config_manager(http_port: int, manager_cls=ConfigManager) -> ConfigManager:
    store = VespaConfigStore(backend_url="http://localhost", backend_port=http_port)
    config_manager = manager_cls(store=store)
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=http_port,
            inference_service_urls=dict(ALL_EMBEDDING_SERVICES),
        )
    )
    return config_manager


def _seed_tenants(config_manager: ConfigManager) -> None:
    """Each tenant's profiles, with the schema registry rows their deploy writes.

    Servability requires both halves; these tenants pin WHICH profiles a
    request grounds on, so every one of their schemas is registered.
    """
    for tenant_id, names in (
        (TENANT_DOCUMENTS, DOCUMENT_PROFILES),
        (TENANT_VIDEO, VIDEO_PROFILES),
        (TENANT_BOTH, DOCUMENT_PROFILES + VIDEO_PROFILES),
    ):
        for name in names:
            profile = _profile(name)
            config_manager.add_backend_profile(profile, tenant_id=tenant_id)
            register_deployed_schema(config_manager, tenant_id, profile.schema_name)


@pytest.fixture(scope="module")
def config_manager(grounding_vespa):
    config_manager = _build_config_manager(grounding_vespa["http_port"])
    _seed_tenants(config_manager)
    return config_manager


def _dispatcher(
    config_manager: ConfigManager, dispatcher_cls=AgentDispatcher
) -> AgentDispatcher:
    return dispatcher_cls(
        agent_registry=AgentRegistry(
            tenant_id=TENANT_DOCUMENTS, config_manager=config_manager
        ),
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(_REPO_ROOT / "configs" / "schemas"),
    )


@pytest.fixture(scope="module")
def _grounding_lm_instance(ensure_served_llms):
    """The provisioned test LM, built once for this module."""
    from tests.fixtures.llm import make_dspy_lm

    return make_dspy_lm()


@pytest.fixture(autouse=True)
def grounding_lm(_grounding_lm_instance):
    """The LM the grounding search rewrites its query through.

    A served runtime binds one at startup. Every test here binds the
    provisioned endpoint so the rewrite runs rather than degrading on a
    missing LM; the root conftest clears ``dspy.settings.lm`` after each test,
    so the binding is per test.
    """
    dspy.configure(lm=_grounding_lm_instance)
    return _grounding_lm_instance


@pytest.fixture(scope="module")
def dispatcher(config_manager):
    return _dispatcher(config_manager)


@pytest.mark.asyncio
class TestGroundingProfilesComeFromTheTenant:
    async def test_persisted_document_profiles_are_what_a_document_query_grounds_on(
        self, dispatcher
    ):
        plan = await dispatcher._grounding_plan(
            DOCUMENT_QUERY, TENANT_DOCUMENTS, {}, None
        )

        assert plan.state == GROUNDING_SEARCHED
        assert plan.modalities == ("document",)
        assert plan.profiles == tuple(DOCUMENT_PROFILES)
        assert plan.undeployed_profiles == ()

    async def test_document_tenant_has_no_profile_for_a_video_query(self, dispatcher):
        plan = await dispatcher._grounding_plan(VIDEO_QUERY, TENANT_DOCUMENTS, {}, None)

        assert plan.state == GROUNDING_NO_PROFILE_FOR_MODALITY
        assert plan.modalities == ("video",)
        assert plan.profiles == ()
        assert plan.undeployed_profiles == ()

    async def test_video_tenant_grounds_on_its_video_profiles(self, dispatcher):
        plan = await dispatcher._grounding_plan(VIDEO_QUERY, TENANT_VIDEO, {}, None)

        assert plan.state == GROUNDING_SEARCHED
        assert plan.modalities == ("video",)
        assert plan.profiles == tuple(VIDEO_PROFILES)
        assert plan.undeployed_profiles == ()

    async def test_tenant_serving_both_picks_the_queried_modality(self, dispatcher):
        document_plan = await dispatcher._grounding_plan(
            DOCUMENT_QUERY, TENANT_BOTH, {}, None
        )
        video_plan = await dispatcher._grounding_plan(
            VIDEO_QUERY, TENANT_BOTH, {}, None
        )

        assert document_plan.state == GROUNDING_SEARCHED
        assert document_plan.profiles == tuple(DOCUMENT_PROFILES)
        assert document_plan.undeployed_profiles == ()
        assert video_plan.state == GROUNDING_SEARCHED
        assert video_plan.profiles == tuple(VIDEO_PROFILES)
        assert video_plan.undeployed_profiles == ()

    async def test_router_modality_decision_selects_the_profiles(self, dispatcher):
        plan = await dispatcher._grounding_plan(
            VIDEO_QUERY,
            TENANT_BOTH,
            {},
            {"detected_modalities": ["document"]},
        )

        assert plan.state == GROUNDING_SEARCHED
        assert plan.modalities == ("document",)
        assert plan.profiles == tuple(DOCUMENT_PROFILES)
        assert plan.undeployed_profiles == ()


# The shipped default video profile, whose schema registration deploys.
BUILT_IN_VIDEO_PROFILE = _SHIPPED_BACKEND["default_profiles"]["video"]["profile"]
AUDIO_QUERY = "summarize the audio recordings about robotics"


def _registered_tenant(config_manager: ConfigManager, label: str) -> str:
    """A tenant as registration leaves it: no stored profile, the built-in
    video schema and the memory and provenance schemas deployed."""
    from cogniverse_runtime.admin.tenant_manager import tenant_base_schemas

    tenant_id = f"grounding_{label}_{uuid.uuid4().hex[:8]}"
    for base_schema_name in tenant_base_schemas(config_manager):
        register_deployed_schema(config_manager, tenant_id, base_schema_name)
    return tenant_id


@pytest.fixture(scope="module")
def registered_config_manager(grounding_vespa):
    """The system tenant carries the memory profile startup affirms, whose
    schema every registered tenant has deployed."""
    from cogniverse_core.memory.manager import affirm_memory_profile

    config_manager = _build_config_manager(grounding_vespa["http_port"])
    affirm_memory_profile(config_manager)
    return config_manager


@pytest.mark.asyncio
class TestBuiltInProfilesTheTenantDeployedAreServed:
    """A registered tenant serves the built-in video profile its registration
    deployed, with or without profiles of its own."""

    async def test_a_registered_tenant_grounds_a_video_query_on_the_built_in_profile(
        self, registered_config_manager
    ):
        tenant_id = _registered_tenant(registered_config_manager, "fresh")

        plan = await _dispatcher(registered_config_manager)._grounding_plan(
            VIDEO_QUERY, tenant_id, {}, None
        )

        assert plan == GroundingPlan(
            ("video",), (BUILT_IN_VIDEO_PROFILE,), GROUNDING_SEARCHED
        )

    async def test_adding_a_document_profile_keeps_the_built_in_video_profile(
        self, registered_config_manager
    ):
        tenant_id = _registered_tenant(registered_config_manager, "withdoc")
        document_profile = _profile(DOCUMENT_PROFILES[0])
        registered_config_manager.add_backend_profile(
            document_profile, tenant_id=tenant_id
        )
        register_deployed_schema(
            registered_config_manager, tenant_id, document_profile.schema_name
        )
        dispatcher = _dispatcher(registered_config_manager)

        video_plan = await dispatcher._grounding_plan(VIDEO_QUERY, tenant_id, {}, None)
        document_plan = await dispatcher._grounding_plan(
            DOCUMENT_QUERY, tenant_id, {}, None
        )

        assert video_plan == GroundingPlan(
            ("video",), (BUILT_IN_VIDEO_PROFILE,), GROUNDING_SEARCHED
        )
        assert document_plan == GroundingPlan(
            ("document",), (DOCUMENT_PROFILES[0],), GROUNDING_SEARCHED
        )

    async def test_a_modality_the_tenant_never_deployed_is_not_served(
        self, registered_config_manager
    ):
        """Shipped audio profiles the tenant never deployed are not its
        profiles: the answer is that it serves no audio, not a list of
        deployments it supposedly owes."""
        tenant_id = _registered_tenant(registered_config_manager, "noaudio")

        plan = await _dispatcher(registered_config_manager)._grounding_plan(
            AUDIO_QUERY, tenant_id, {}, None
        )

        assert plan == GroundingPlan(("audio",), (), GROUNDING_NO_PROFILE_FOR_MODALITY)

    async def test_profile_selection_offers_exactly_the_deployed_built_in_profile(
        self, registered_config_manager
    ):
        """The memory schema is deployed too, but the memory profile is not a
        search profile."""
        from cogniverse_synthetic.utils.profile_servability import (
            tenant_usable_profile_names,
        )

        tenant_id = _registered_tenant(registered_config_manager, "selection")

        assert await asyncio.to_thread(
            tenant_usable_profile_names, registered_config_manager, tenant_id
        ) == [BUILT_IN_VIDEO_PROFILE]

    async def test_a_stored_profile_on_the_built_in_schema_owns_that_schema(
        self, registered_config_manager
    ):
        """The tenant's own profile wrote the schema's documents with its own
        encoder, so the built-in profile declaring the same schema is not
        offered beside it."""
        from cogniverse_synthetic.utils.profile_servability import (
            tenant_usable_profile_names,
        )

        tenant_id = _registered_tenant(registered_config_manager, "claimed")
        registered_config_manager.add_backend_profile(
            BackendProfileConfig.from_dict(
                "tenant_video", _SHIPPED_PROFILE_DATA[BUILT_IN_VIDEO_PROFILE]
            ),
            tenant_id=tenant_id,
        )

        assert await asyncio.to_thread(
            tenant_usable_profile_names, registered_config_manager, tenant_id
        ) == ["tenant_video"]

    async def test_a_tenant_override_of_a_built_in_profile_is_served_merged(
        self, registered_config_manager
    ):
        """A stored override names only what it changes; the served profile
        is the shipped one with the override on top, as search resolves it."""
        from cogniverse_synthetic.utils.profile_servability import (
            servable_tenant_profiles,
        )

        tenant_id = _registered_tenant(registered_config_manager, "override")
        registered_config_manager.add_backend_profile(
            BackendProfileConfig(
                profile_name=BUILT_IN_VIDEO_PROFILE,
                description="tenant override",
            ),
            tenant_id=tenant_id,
        )

        served = await asyncio.to_thread(
            servable_tenant_profiles, registered_config_manager, tenant_id
        )

        assert [name for name, _ in served] == [BUILT_IN_VIDEO_PROFILE]
        profile = served[0][1]
        shipped = _SHIPPED_PROFILE_DATA[BUILT_IN_VIDEO_PROFILE]
        assert (
            profile.description,
            profile.schema_name,
            profile.embedding_model,
            profile.to_dict()["inference_services"],
        ) == (
            "tenant override",
            shipped["schema_name"],
            shipped["embedding_model"],
            shipped["inference_services"],
        )

    async def test_concurrent_resolutions_across_tenants_never_bleed(
        self, registered_config_manager
    ):
        """Twenty resolutions on worker threads, released together, for a
        registered tenant and one that also stored a document profile: each
        returns exactly its own tenant's profiles."""
        from cogniverse_synthetic.utils.profile_servability import (
            tenant_usable_profile_names,
        )

        fresh = _registered_tenant(registered_config_manager, "bleed_fresh")
        with_document = _registered_tenant(registered_config_manager, "bleed_doc")
        document_profile = _profile(DOCUMENT_PROFILES[0])
        registered_config_manager.add_backend_profile(
            document_profile, tenant_id=with_document
        )
        register_deployed_schema(
            registered_config_manager, with_document, document_profile.schema_name
        )
        tenants = [fresh, with_document] * 10
        barrier = threading.Barrier(len(tenants))

        def resolve(tenant_id: str) -> list[str]:
            barrier.wait()
            return tenant_usable_profile_names(registered_config_manager, tenant_id)

        answers = await asyncio.gather(
            *(asyncio.to_thread(resolve, tenant_id) for tenant_id in tenants)
        )

        assert (
            answers
            == [
                [BUILT_IN_VIDEO_PROFILE],
                [BUILT_IN_VIDEO_PROFILE, DOCUMENT_PROFILES[0]],
            ]
            * 10
        )

    async def test_a_paused_config_store_raises_for_a_registered_tenant(
        self, grounding_vespa, registered_config_manager
    ):
        """A tenant with no stored profile reads its catalog and its deployed
        schemas from the store; an outage raises instead of reading as a
        tenant with nothing to serve."""
        from cogniverse_synthetic.utils.profile_servability import (
            tenant_usable_profile_names,
        )

        tenant_id = _registered_tenant(registered_config_manager, "outage")
        cold = _build_config_manager(grounding_vespa["http_port"])
        subprocess.run(
            ["docker", "pause", grounding_vespa["container_name"]], check=True
        )
        try:
            with pytest.raises(ConfigStoreUnavailableError):
                await asyncio.to_thread(tenant_usable_profile_names, cold, tenant_id)
        finally:
            subprocess.run(
                ["docker", "unpause", grounding_vespa["container_name"]], check=True
            )

        assert await asyncio.to_thread(
            tenant_usable_profile_names, cold, tenant_id
        ) == [BUILT_IN_VIDEO_PROFILE]


@pytest.mark.asyncio
class TestAnswerEnvelopeStatesItsGrounding:
    async def test_nothing_to_search_answers_that_without_calling_the_model(
        self, dispatcher
    ):
        result = await dispatcher._execute_summarization_task(
            VIDEO_QUERY, TENANT_DOCUMENTS
        )

        expected = (
            f"Tenant {TENANT_DOCUMENTS} serves no video content, so there is "
            "nothing to search for this request."
        )
        assert result["status"] == "success"
        assert result["agent"] == "summarizer_agent"
        assert result["message"] == expected
        assert result["result"]["summary"] == expected
        assert result["result"]["key_points"] == []
        assert result["grounding"] == {
            "state": GROUNDING_NO_PROFILE_FOR_MODALITY,
            "modalities": ["video"],
            "profiles": [],
            "degraded_profiles": [],
            "degraded_query_rewrite": None,
            "undeployed_profiles": [],
            "result_count": 0,
        }


@pytest.mark.asyncio
class TestPausedBackendKeepsTheOutageDistinguishable:
    async def test_paused_config_store_reports_the_outage_not_an_empty_tenant(
        self, grounding_vespa, config_manager
    ):
        cold = _dispatcher(_build_config_manager(grounding_vespa["http_port"]))
        subprocess.run(
            ["docker", "pause", grounding_vespa["container_name"]], check=True
        )
        try:
            with pytest.raises(AnswerGroundingUnavailable) as failure:
                await cold._resolve_answer_search_results(
                    DOCUMENT_QUERY, TENANT_DOCUMENTS, None, top_k=10
                )
        finally:
            subprocess.run(
                ["docker", "unpause", grounding_vespa["container_name"]], check=True
            )

        # An outage is an unknown result, never a tenant with nothing to search:
        # the latter answers, this fails the turn.
        assert failure.value.tenant_id == TENANT_DOCUMENTS
        assert failure.value.reason.startswith("profile resolution failed: ")
        assert failure.value.profiles == ()

        recovered = await _dispatcher(config_manager)._grounding_plan(
            DOCUMENT_QUERY, TENANT_DOCUMENTS, {}, None
        )
        assert recovered.state == GROUNDING_SEARCHED
        assert recovered.modalities == ("document",)
        assert recovered.profiles == tuple(DOCUMENT_PROFILES)
        assert recovered.undeployed_profiles == ()


@pytest.mark.asyncio
class TestGroundingResolutionLeavesTheLoopFree:
    async def test_twenty_concurrent_resolutions_keep_the_loop_responsive(
        self, grounding_vespa
    ):
        reads = {"held": False, "in_flight": 0, "peak": 0}
        arrived = threading.Condition()

        class HeldProfileReads(ConfigManager):
            """The real manager whose profile read, once held, waits until 20
            reads are in flight together, so overlap is forced rather than
            left to timing; reads made on the loop would never overlap."""

            def list_backend_profiles(self, *args, **kwargs):
                if not reads["held"]:
                    return super().list_backend_profiles(*args, **kwargs)
                with arrived:
                    reads["in_flight"] += 1
                    reads["peak"] = max(reads["peak"], reads["in_flight"])
                    arrived.notify_all()
                    arrived.wait_for(lambda: reads["peak"] >= 20, timeout=10)
                try:
                    return super().list_backend_profiles(*args, **kwargs)
                finally:
                    with arrived:
                        reads["in_flight"] -= 1

        held = _build_config_manager(
            grounding_vespa["http_port"], manager_cls=HeldProfileReads
        )
        for name in DOCUMENT_PROFILES:
            profile = _profile(name)
            held.add_backend_profile(profile, tenant_id=TENANT_DOCUMENTS)
            register_deployed_schema(held, TENANT_DOCUMENTS, profile.schema_name)
        dispatcher = _dispatcher(held)
        await dispatcher._grounding_plan(DOCUMENT_QUERY, TENANT_DOCUMENTS, {}, None)
        reads["held"] = True

        gaps: list[float] = []

        async def ticker():
            previous = time.perf_counter()
            while True:
                await asyncio.sleep(0.005)
                now = time.perf_counter()
                gaps.append(now - previous)
                previous = now

        tick = asyncio.create_task(ticker())
        try:
            plans = await asyncio.gather(
                *(
                    dispatcher._grounding_plan(
                        DOCUMENT_QUERY, TENANT_DOCUMENTS, {}, None
                    )
                    for _ in range(20)
                )
            )
        finally:
            tick.cancel()
            await asyncio.gather(tick, return_exceptions=True)

        assert (
            plans
            == [
                GroundingPlan(
                    ("document",), tuple(DOCUMENT_PROFILES), GROUNDING_SEARCHED
                )
            ]
            * 20
        )
        # Offloaded, the 20 held reads are in flight together while the loop
        # keeps ticking; run on the loop, the first would hold it for 10s.
        assert reads["peak"] == 20
        assert gaps and max(gaps) < 0.05, (
            f"loop ticked {len(gaps)} times, max gap "
            f"{max(gaps, default=float('inf')):.4f}s"
        )


# --- Grounding against a real corpus -----------------------------------------
#
# The tests above pin WHICH profiles a tenant grounds on. These pin what the
# search returns: a second Vespa this module owns, carrying the document
# content schemas as well as the config store, with the tenant's profiles on the
# text embedder encoding through the served model.

TENANT_RETRIEVAL = "grounding_retrieval"
TENANT_FANOUT = "grounding_fanout"


def _embedding_service(name: str) -> str | None:
    return (_SHIPPED_PROFILE_DATA[name].get("inference_services") or {}).get(
        "embedding"
    )


# The two shipped document profiles that hold the text embedder's vectors, so
# either is fed the same text.
RETRIEVAL_PROFILES = [
    name for name in DOCUMENT_PROFILES if _embedding_service(name) == TEXT_SERVICE
]
FANOUT_PROFILES = DOCUMENT_PROFILES
FANOUT_SCHEMAS = tuple(
    dict.fromkeys(
        _SHIPPED_PROFILE_DATA[name]["schema_name"] for name in FANOUT_PROFILES
    )
)
# The fan-out legs whose encoders this module does not serve, in fan-out order.
UNSERVED_ENCODER_PROFILES = [
    name for name in FANOUT_PROFILES if _embedding_service(name) != TEXT_SERVICE
]
# The unserved leg the stall tests point at a test-owned endpoint.
COLPALI_PROFILE = next(
    name
    for name in UNSERVED_ENCODER_PROFILES
    if _embedding_service(name) == "vllm_colpali"
)

# Two documents with no vocabulary in common, so every profile's ranking of
# them agrees and an order pin fails when the query changes rather than
# resolving a near-tie by fusion tie-break.
CORPUS = (
    {
        "id": "grounding_harbour_dredging",
        "title": "Harbour Dredging Survey",
        "text": (
            "The dredging survey recorded silt accumulation across the tidal "
            "basin and recommends removing sediment from the northern berth "
            "before the winter shipping season begins."
        ),
    },
    {
        "id": "grounding_beekeeping_winter",
        "title": "Winter Beekeeping Manual",
        "text": (
            "Overwintering colonies need ventilated hives and candy board "
            "feeding, because the cluster warms itself and opening a hive "
            "during frost chills the brood."
        ),
    },
)
CORPUS_ID = "grounding_corpus"
# The pipeline ids a fed window "<corpus>_<document id>_w<index>" and a hit
# resolves to the window that matched, so the pins name what ingestion actually
# wrote. Each corpus entry fits one window, which the feed result below pins.
HARBOUR_ID, BEEKEEPING_ID = (f"{CORPUS_ID}_{entry['id']}_w0000" for entry in CORPUS)
HARBOUR_QUERY = "silt accumulation across the tidal basin"
BEEKEEPING_QUERY = "candy board feeding for overwintering colonies"

SHIPPED_GROUNDING_BUDGET_S = json.loads(
    (_REPO_ROOT / "configs" / "config.json").read_text()
)[GROUNDING_SEARCH_TIMEOUT_KEY]


@pytest.fixture(scope="module")
def retrieval_vespa():
    """A Vespa carrying this module's config store AND document content."""
    from cogniverse_vespa.metadata_schemas import (
        create_config_metadata_schema,
        create_organization_metadata_schema,
        create_tenant_metadata_schema,
    )
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager
    from tests.conftest import _shared_vespa_application_package

    manager = VespaDockerManager()
    info = manager.start_container(f"grounding-corpus-{uuid.uuid4().hex}")
    try:
        manager.wait_for_config_ready(info)
        package = _shared_vespa_application_package(
            [
                create_config_metadata_schema(),
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
            ]
        )
        VespaSchemaManager(
            backend_endpoint="http://localhost", backend_port=info["config_port"]
        )._deploy_package(lambda: package)
        manager.wait_for_application_ready(info)
        yield info
    finally:
        manager.stop_container(info)


def _retrieval_config_manager(info, text_embedder_url: str) -> ConfigManager:
    """Config store on the corpus Vespa, the text embedder served, everything
    else not."""
    config_manager = ConfigManager(
        store=VespaConfigStore(
            backend_url="http://localhost", backend_port=info["http_port"]
        )
    )
    service_urls = dict(ALL_EMBEDDING_SERVICES)
    service_urls[TEXT_SERVICE] = text_embedder_url
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=info["http_port"],
            inference_service_urls=service_urls,
        )
    )
    for tenant_id, names in (
        (TENANT_RETRIEVAL, RETRIEVAL_PROFILES),
        (TENANT_FANOUT, FANOUT_PROFILES),
    ):
        for name in names:
            config_manager.add_backend_profile(_profile(name), tenant_id=tenant_id)
        _set_search_rewrite(config_manager, tenant_id, True)
    return config_manager


def _set_search_rewrite(config_manager: ConfigManager, tenant_id: str, on: bool):
    config_manager.set_routing_config(
        RoutingConfigUnified(tenant_id=tenant_id, search_query_rewrite=on),
        tenant_id=tenant_id,
    )


CORPUS_SCHEMAS = tuple(
    _SHIPPED_PROFILE_DATA[name]["schema_name"] for name in RETRIEVAL_PROFILES
)


def _tenant_backend(config_manager: ConfigManager, tenant_id: str):
    """The ingestion backend the worker builds for a tenant."""
    from cogniverse_runtime.ingestion.processors.embedding_generator.backend_factory import (  # noqa: E501
        BackendFactory,
    )

    return BackendFactory.create(
        "vespa",
        tenant_id,
        {},
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(_REPO_ROOT / "configs" / "schemas"),
    )


@pytest.fixture(scope="module")
def retrieval_config_manager(retrieval_vespa, text_embedder_url):
    return _retrieval_config_manager(retrieval_vespa, text_embedder_url)


@pytest.fixture(scope="module")
def seeded_corpus(retrieval_config_manager, text_embedder_url):
    """The two documents, in every schema this module's tenants search.

    Fed through the tenant's own ingestion backend, so the tenant-scoped
    schemas are deployed by the same path first ingest uses in production and
    the search reads what ingestion wrote. Document ids are the corpus's own,
    so a re-run overwrites in place instead of accumulating.
    """
    for tenant_id, schemas in (
        (TENANT_RETRIEVAL, CORPUS_SCHEMAS),
        (TENANT_FANOUT, FANOUT_SCHEMAS),
    ):
        backend = _tenant_backend(retrieval_config_manager, tenant_id)
        backend.schema_registry.deploy_schemas(tenant_id, list(schemas))
        for schema in CORPUS_SCHEMAS:
            result = feed_text_documents(
                backend_client=backend,
                schema_name=schema,
                inference_url=text_embedder_url,
                documents=CORPUS,
                corpus_id=CORPUS_ID,
            )
            assert (
                result.documents_fed,
                result.documents_processed,
                result.errors,
            ) == (len(CORPUS), len(CORPUS), [])
    time.sleep(3)
    return CORPUS


@pytest.fixture(scope="module")
def retrieval_dispatcher(retrieval_config_manager, seeded_corpus):
    return _dispatcher(retrieval_config_manager)


@pytest.fixture
def answering_lm(ensure_served_llms, retrieval_config_manager):
    """The rewrite LM, answering, and its window read the way a runtime worker
    reads it at startup, before the test holds a rewrite to its budget.

    The Modal student scales to zero when idle and answers its first request
    only after its cold start; a rewrite then overruns the budget and the
    search is correctly reported degraded, which is not the state these tests
    pin.
    """
    from cogniverse_foundation.config.utils import get_config
    from cogniverse_runtime.main import preload_served_context_windows
    from tests.fixtures.llm import wait_for_test_lm_to_answer

    wait_for_test_lm_to_answer()
    preload_served_context_windows(
        get_config(
            tenant_id=TENANT_RETRIEVAL, config_manager=retrieval_config_manager
        ).get_llm_config(),
        retrieval_config_manager.get_system_config().inference_service_urls,
    )


def _hit_ids(grounding) -> list[str]:
    return [hit["id"] for hit in grounding.hits]


@pytest.mark.asyncio
@pytest.mark.usefixtures("answering_lm")
class TestGroundingSearchReturnsTheTenantsDocuments:
    """The grounding search returns THIS tenant's documents, ranked."""

    async def test_the_queried_document_ranks_first(self, retrieval_dispatcher):
        grounding = await retrieval_dispatcher._resolve_answer_search_results(
            HARBOUR_QUERY, TENANT_RETRIEVAL, None, top_k=10
        )

        assert grounding.state == GROUNDING_SEARCHED
        assert list(grounding.profiles) == RETRIEVAL_PROFILES
        assert _hit_ids(grounding) == [HARBOUR_ID, BEEKEEPING_ID]

    async def test_querying_the_other_document_flips_the_order(
        self, retrieval_dispatcher
    ):
        """The order pin has teeth: the same corpus, the other query."""
        grounding = await retrieval_dispatcher._resolve_answer_search_results(
            BEEKEEPING_QUERY, TENANT_RETRIEVAL, None, top_k=10
        )

        assert grounding.state == GROUNDING_SEARCHED
        assert _hit_ids(grounding) == [BEEKEEPING_ID, HARBOUR_ID]

    async def test_summarizer_envelope_reports_the_grounding_it_searched(
        self, retrieval_dispatcher, ensure_served_llms
    ):
        result = await retrieval_dispatcher._execute_summarization_task(
            HARBOUR_QUERY, TENANT_RETRIEVAL
        )

        assert result["grounding"] == {
            "state": GROUNDING_SEARCHED,
            "modalities": [],
            "profiles": RETRIEVAL_PROFILES,
            "degraded_profiles": [],
            "degraded_query_rewrite": None,
            "undeployed_profiles": [],
            "result_count": len(CORPUS),
        }


def _reset_query_encoder_cache() -> None:
    """Drop the process-wide encoder cache.

    ``QueryEncoderFactory`` keys encoders by (model, service name, dim) and not
    by the resolved URL, so a service pointed at a different endpoint between
    tests would otherwise reuse the first endpoint's client.
    """
    from cogniverse_core.query.encoders import QueryEncoderFactory

    QueryEncoderFactory._encoder_cache.clear()
    QueryEncoderFactory._encoder_key_locks.clear()


class _StubEncoderService(http.server.BaseHTTPRequestHandler):
    """Answers every encode request with ``delay_s`` then a 503."""

    delay_s = 0.0

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        time.sleep(type(self).delay_s)
        self.send_response(503)
        self.end_headers()
        self.wfile.write(b"encoder unavailable")

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self.do_POST()

    def log_message(self, *args):
        return


@contextlib.contextmanager
def _stub_encoder_service(delay_s: float):
    """A served endpoint that stalls ``delay_s`` and then fails."""
    handler = type("_Stub", (_StubEncoderService,), {"delay_s": delay_s})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class _DelayingProxy(http.server.BaseHTTPRequestHandler):
    """Forwards every request to ``upstream`` after ``delay_s``."""

    upstream = ""
    delay_s = 0.0

    def _forward(self, method: str):
        time.sleep(type(self).delay_s)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        reply = httpx.request(
            method,
            f"{type(self).upstream}{self.path}",
            content=body,
            headers={"Content-Type": self.headers.get("Content-Type", "")},
            timeout=60,
        )
        self.send_response(reply.status_code)
        self.send_header("Content-Type", reply.headers.get("content-type", ""))
        self.send_header("Content-Length", str(len(reply.content)))
        self.end_headers()
        self.wfile.write(reply.content)

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self._forward("POST")

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self._forward("GET")

    def log_message(self, *args):
        return


@contextlib.contextmanager
def _delaying_proxy(upstream: str, delay_s: float):
    """An endpoint that answers as ``upstream`` does, ``delay_s`` later."""
    handler = type(
        "_Delayed", (_DelayingProxy,), {"upstream": upstream, "delay_s": delay_s}
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextlib.contextmanager
def _restoring_retrieval_config(retrieval_vespa, text_embedder_url: str):
    """Put the module's system config (its text embedder at ``text_embedder_url``) back after a
    test that points its services elsewhere."""
    try:
        yield
    finally:
        _retrieval_config_manager(retrieval_vespa, text_embedder_url)
        _reset_query_encoder_cache()


def _dispatcher_with_colpali_at(
    retrieval_vespa, text_embedder_url: str, colpali_url: str
):
    """A dispatcher whose visual document profile encodes at ``colpali_url``."""
    config_manager = _retrieval_config_manager(retrieval_vespa, text_embedder_url)
    system_config = config_manager.get_system_config()
    service_urls = dict(system_config.inference_service_urls)
    service_urls[
        _SHIPPED_PROFILE_DATA[COLPALI_PROFILE]["inference_services"]["embedding"]
    ] = colpali_url
    config_manager.set_system_config(
        dataclasses.replace(system_config, inference_service_urls=service_urls)
    )
    _reset_query_encoder_cache()
    return _dispatcher(config_manager)


@pytest.mark.asyncio
@pytest.mark.usefixtures("answering_lm")
class TestUnreachableEncodersDegradeTheGrounding:
    """Fan-out legs whose encoders are unreachable are named, not erased."""

    async def test_healthy_profiles_still_rank_and_the_failed_ones_are_named(
        self, retrieval_config_manager, seeded_corpus
    ):
        dispatcher = _dispatcher(retrieval_config_manager)

        grounding = await dispatcher._resolve_answer_search_results(
            HARBOUR_QUERY, TENANT_FANOUT, None, top_k=10
        )

        assert grounding.state == GROUNDING_SEARCHED_DEGRADED
        assert list(grounding.profiles) == RETRIEVAL_PROFILES
        assert grounding.degraded_profiles == tuple(
            (name, "encode_failed") for name in UNSERVED_ENCODER_PROFILES
        )
        assert _hit_ids(grounding) == [HARBOUR_ID, BEEKEEPING_ID]
        assert grounding.envelope() == {
            "state": GROUNDING_SEARCHED_DEGRADED,
            "modalities": [],
            "profiles": RETRIEVAL_PROFILES,
            "degraded_profiles": [
                {"profile": name, "reason": "encode_failed"}
                for name in UNSERVED_ENCODER_PROFILES
            ],
            "degraded_query_rewrite": None,
            "undeployed_profiles": [],
            "result_count": len(CORPUS),
        }


@pytest.mark.asyncio
class TestGroundingSearchIsBounded:
    """A leg that never answers is named and left behind at the budget; the
    legs that did answer still ground the reply."""

    # The legs stop at the budget less the fusion reserve; what the grounding
    # resolves before its budget starts (profiles, budget read) comes on top.
    LOWER_S = SHIPPED_GROUNDING_BUDGET_S - ENSEMBLE_FUSION_RESERVE_S - 0.5
    UPPER_S = SHIPPED_GROUNDING_BUDGET_S + 1.0

    @staticmethod
    def _assert_grounded_without_the_hung_leg(grounding):
        assert grounding.state == GROUNDING_SEARCHED_DEGRADED
        assert list(grounding.profiles) == RETRIEVAL_PROFILES
        assert grounding.degraded_profiles == tuple(
            (name, "timeout" if name == COLPALI_PROFILE else "encode_failed")
            for name in UNSERVED_ENCODER_PROFILES
        )
        assert _hit_ids(grounding) == [HARBOUR_ID, BEEKEEPING_ID]

    async def test_a_hung_leg_is_named_and_the_rest_ground_the_reply(
        self, retrieval_vespa, text_embedder_url, seeded_corpus
    ):
        with _stub_encoder_service(delay_s=SHIPPED_GROUNDING_BUDGET_S * 20) as stub:
            dispatcher = _dispatcher_with_colpali_at(
                retrieval_vespa, text_embedder_url, stub
            )
            gaps = []
            finished = asyncio.Event()

            async def heartbeat():
                last = time.perf_counter()
                while not finished.is_set():
                    await asyncio.sleep(0.05)
                    now = time.perf_counter()
                    gaps.append(now - last)
                    last = now

            beat = asyncio.create_task(heartbeat())
            elapsed = []
            outcomes = []
            # The second grounding runs while the first one's hung leg is
            # still blocked in its worker thread.
            for _ in range(2):
                started = time.perf_counter()
                outcomes.append(
                    await dispatcher._resolve_answer_search_results(
                        HARBOUR_QUERY, TENANT_FANOUT, None, top_k=10
                    )
                )
                elapsed.append(time.perf_counter() - started)
            finished.set()
            await beat
        _reset_query_encoder_cache()

        # The hung leg waits in a worker thread: the event loop that serves
        # every other request keeps turning through the budget and after it.
        assert max(gaps) < 1.0, f"event loop stalled for {max(gaps):.2f}s"
        for grounding in outcomes:
            self._assert_grounded_without_the_hung_leg(grounding)
        assert [self.LOWER_S <= e < self.UPPER_S for e in elapsed] == [True, True], (
            f"budget {SHIPPED_GROUNDING_BUDGET_S}s, returned in {elapsed}"
        )

    async def test_concurrent_dispatches_all_return_at_the_budget(
        self, retrieval_vespa, text_embedder_url, seeded_corpus
    ):
        concurrency = 4
        with _stub_encoder_service(delay_s=SHIPPED_GROUNDING_BUDGET_S * 20) as stub:
            dispatcher = _dispatcher_with_colpali_at(
                retrieval_vespa, text_embedder_url, stub
            )
            barrier = asyncio.Barrier(concurrency)

            async def ground():
                await barrier.wait()
                return await dispatcher._resolve_answer_search_results(
                    HARBOUR_QUERY, TENANT_FANOUT, None, top_k=10
                )

            started = time.perf_counter()
            outcomes = await asyncio.gather(*(ground() for _ in range(concurrency)))
            elapsed = time.perf_counter() - started
        _reset_query_encoder_cache()

        for grounding in outcomes:
            self._assert_grounded_without_the_hung_leg(grounding)
        assert self.LOWER_S <= elapsed < self.UPPER_S, (
            f"{concurrency} concurrent dispatches took {elapsed:.2f}s against a "
            f"{SHIPPED_GROUNDING_BUDGET_S}s budget"
        )

    async def test_two_stalled_encoders_cost_one_stall(
        self, retrieval_vespa, text_embedder_url, seeded_corpus
    ):
        """The legs encoding through ColPali and through the text embedder
        stall together: one stall's time if the fan-out runs them in parallel, two
        if it ran them in turn."""
        stall_s = 2.0
        with (
            _stub_encoder_service(delay_s=stall_s) as colpali,
            _delaying_proxy(text_embedder_url, stall_s) as embedder,
            _restoring_retrieval_config(retrieval_vespa, text_embedder_url),
        ):
            dispatcher = _dispatcher_with_colpali_at(retrieval_vespa, embedder, colpali)
            # Builds this dispatcher's search agents and encoder clients.
            await dispatcher._execute_search_task(
                BEEKEEPING_QUERY,
                TENANT_FANOUT,
                top_k=10,
                enrichment={
                    "profiles": list(FANOUT_PROFILES),
                    "enhanced_query": BEEKEEPING_QUERY,
                },
            )
            started = time.perf_counter()
            search = await dispatcher._execute_search_task(
                HARBOUR_QUERY,
                TENANT_FANOUT,
                top_k=10,
                enrichment={
                    "profiles": list(FANOUT_PROFILES),
                    "enhanced_query": HARBOUR_QUERY,
                },
            )
            elapsed = time.perf_counter() - started
        _reset_query_encoder_cache()

        assert [hit["id"] for hit in search["results"]] == [HARBOUR_ID, BEEKEEPING_ID]
        assert search["degraded_profiles"] == [
            {"profile": name, "reason": "encode_failed"}
            for name in UNSERVED_ENCODER_PROFILES
        ]
        assert stall_s <= elapsed < 1.5 * stall_s, (
            f"two encoders stalled {stall_s}s each, the search took {elapsed:.2f}s"
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("answering_lm")
class TestConcurrentDispatchesDeriveProfilesPerRequest:
    """Concurrent grounding derives each request's own tenant's profiles."""

    async def test_every_in_flight_request_derives_its_own_tenants_profiles(
        self, retrieval_config_manager, seeded_corpus
    ):
        per_tenant = 6
        tenants = [TENANT_RETRIEVAL, TENANT_FANOUT] * per_tenant
        # Every derivation blocks until all of them are in flight, so a
        # serialized implementation breaks the barrier instead of passing.
        barrier = threading.Barrier(len(tenants), timeout=60)
        counts: collections.Counter = collections.Counter()
        counts_lock = threading.Lock()

        class CountingDispatcher(AgentDispatcher):
            def _servable_grounding_profiles(self, tenant_id, modalities):
                with counts_lock:
                    counts[tenant_id] += 1
                barrier.wait()
                return super()._servable_grounding_profiles(tenant_id, modalities)

        dispatcher = _dispatcher(retrieval_config_manager, CountingDispatcher)

        plans = await asyncio.gather(
            *(
                dispatcher._grounding_plan(HARBOUR_QUERY, tenant_id, {}, None)
                for tenant_id in tenants
            )
        )

        assert dict(counts) == {
            TENANT_RETRIEVAL: per_tenant,
            TENANT_FANOUT: per_tenant,
        }
        assert [list(plan.profiles) for plan in plans] == [
            RETRIEVAL_PROFILES if tenant_id == TENANT_RETRIEVAL else FANOUT_PROFILES
            for tenant_id in tenants
        ]
        assert {plan.state for plan in plans} == {GROUNDING_SEARCHED}
        assert {plan.undeployed_profiles for plan in plans} == {()}


@pytest.mark.asyncio
@pytest.mark.usefixtures("answering_lm")
class TestEnsembleFanOutCost:
    """What the fan-out costs, and that it is paid in parallel."""

    RUNS = 5
    STALLED_LEG_DELAY_S = 4.0

    async def _time_search(self, dispatcher, profiles, runs):
        durations = []
        for _ in range(runs):
            started = time.perf_counter()
            search = await dispatcher._execute_search_task(
                HARBOUR_QUERY,
                TENANT_RETRIEVAL,
                top_k=10,
                enrichment={"profiles": list(profiles)},
            )
            durations.append(time.perf_counter() - started)
            assert [hit["id"] for hit in search["results"]] == [
                HARBOUR_ID,
                BEEKEEPING_ID,
            ]
        return durations

    async def test_fan_out_cost_is_paid_in_parallel_and_fits_the_budget(
        self,
        retrieval_vespa,
        retrieval_config_manager,
        text_embedder_url,
        seeded_corpus,
    ):
        dispatcher = _dispatcher(retrieval_config_manager)

        plan_durations = []
        for _ in range(self.RUNS):
            started = time.perf_counter()
            plan = await dispatcher._grounding_plan(
                HARBOUR_QUERY, TENANT_RETRIEVAL, {}, None
            )
            plan_durations.append(time.perf_counter() - started)
            assert plan.state == GROUNDING_SEARCHED
            assert plan.profiles == tuple(RETRIEVAL_PROFILES)
            assert plan.undeployed_profiles == ()

        # Cold: no cached SearchAgent and no cached encoder, the state a pod
        # is in for its first grounded answer.
        dispatcher._search_agent_cache.clear()
        _reset_query_encoder_cache()
        cold_two_legs = await self._time_search(dispatcher, RETRIEVAL_PROFILES, 1)
        dispatcher._search_agent_cache.clear()
        _reset_query_encoder_cache()
        cold_one_leg = await self._time_search(dispatcher, RETRIEVAL_PROFILES[:1], 1)

        one_leg = await self._time_search(dispatcher, RETRIEVAL_PROFILES[:1], self.RUNS)
        two_legs = await self._time_search(dispatcher, RETRIEVAL_PROFILES, self.RUNS)

        with (
            _stub_encoder_service(delay_s=self.STALLED_LEG_DELAY_S) as colpali,
            _delaying_proxy(text_embedder_url, self.STALLED_LEG_DELAY_S) as embedder,
            _restoring_retrieval_config(retrieval_vespa, text_embedder_url),
        ):
            delayed = _dispatcher_with_colpali_at(retrieval_vespa, embedder, colpali)
            # The legs it is compared against are timed warm, so this one is
            # too: the first call builds this dispatcher's search agents and
            # encoder clients, on another query so the timed one is encoded.
            await delayed._resolve_answer_search_results(
                BEEKEEPING_QUERY, TENANT_FANOUT, None, top_k=10
            )
            # Timed as the legs it is compared against are: the search alone,
            # without the grounding plan that precedes it.
            started = time.perf_counter()
            stalled = await delayed._execute_search_task(
                HARBOUR_QUERY,
                TENANT_FANOUT,
                top_k=10,
                enrichment={"profiles": list(FANOUT_PROFILES)},
            )
            stalled_fan_out = time.perf_counter() - started
            grounding = await delayed._resolve_answer_search_results(
                HARBOUR_QUERY, TENANT_FANOUT, None, top_k=10
            )
        _reset_query_encoder_cache()
        assert [hit["id"] for hit in stalled["results"]] == [
            HARBOUR_ID,
            BEEKEEPING_ID,
        ]

        print(
            "\ngrounding fan-out latency (seconds)\n"
            f"  _grounding_plan            n={self.RUNS} "
            f"min={min(plan_durations):.3f} max={max(plan_durations):.3f}\n"
            f"  1 profile  warm            n={self.RUNS} "
            f"min={min(one_leg):.3f} max={max(one_leg):.3f}\n"
            f"  1 profile  cold            {cold_one_leg[0]:.3f}\n"
            f"  2 profiles warm (ensemble) n={self.RUNS} "
            f"min={min(two_legs):.3f} max={max(two_legs):.3f}\n"
            f"  2 profiles cold (ensemble) {cold_two_legs[0]:.3f}\n"
            f"  {len(FANOUT_PROFILES)} profiles, both encoders stalled "
            f"{self.STALLED_LEG_DELAY_S}s: "
            f"{stalled_fan_out:.3f}\n"
            f"  profiles: {', '.join(FANOUT_PROFILES)}\n"
            f"  shipped budget: {SHIPPED_GROUNDING_BUDGET_S}s"
        )

        # The ColPali leg and the text embedder's legs each stall for
        # STALLED_LEG_DELAY_S: one stall when the fan-out is paid in parallel,
        # at least two when the legs run in turn. The lower bound proves the
        # stalled legs were awaited rather than skipped.
        assert (
            self.STALLED_LEG_DELAY_S <= stalled_fan_out < 1.5 * self.STALLED_LEG_DELAY_S
        ), (
            f"two encoders stalled {self.STALLED_LEG_DELAY_S}s each, the "
            f"fan-out took {stalled_fan_out:.3f}s"
        )
        assert grounding.degraded_profiles == tuple(
            (name, "encode_failed") for name in UNSERVED_ENCODER_PROFILES
        )
        assert _hit_ids(grounding) == [HARBOUR_ID, BEEKEEPING_ID]
        # Every measured path, cold included, fits the shipped budget.
        assert (
            max([*one_leg, *two_legs, cold_one_leg[0], cold_two_legs[0]])
            < SHIPPED_GROUNDING_BUDGET_S
        )


# --- One query rewrite, whatever the profile count ----------------------------
#
# The single-profile path ran the SearchAgent's DSPy rewrite and the ensemble
# path skipped it, so the same question reached Vespa as two different queries
# depending only on how many profiles the tenant serves. These pin that both
# paths rewrite once, through the tenant's LM, inside the grounding budget, and
# that a rewrite that fails or hangs still searches — on the original query,
# named in the outcome.

REWRITE_QUERY = "what did the survey say about silt in the tidal basin"
REWRITE_QUERY_SINGLE_COST = "which berth needs its sediment removed before winter"
REWRITE_QUERY_ENSEMBLE_COST = "how much silt did the basin survey record"
REWRITE_QUERY_NO_LM = "silt in the northern berth before the winter season"
# The bound the dispatcher hands the rewrite out of the shipped budget: the
# measured rewrite ceiling, capped by what the budget leaves after the
# retrieval reserve.
GROUNDING_REWRITE_BUDGET_S = dispatched_query_rewrite_budget_s(
    SHIPPED_GROUNDING_BUDGET_S
)


def _counting_test_lm():
    """The provisioned test LM, counting every round trip it serves."""
    from tests.fixtures.llm import (
        resolve_api_key,
        resolve_base_url,
        resolve_prefixed_model,
    )

    class _CountingLM(dspy.LM):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.calls = 0
            self.requests = []

        def __call__(self, *args, **kwargs):
            self.calls += 1
            self.requests.append(kwargs.get("messages"))
            return super().__call__(*args, **kwargs)

    return _CountingLM(
        model=resolve_prefixed_model(),
        api_base=resolve_base_url(),
        api_key=resolve_api_key(),
    )


def _dead_port() -> int:
    """A port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _StubLLMService(http.server.BaseHTTPRequestHandler):
    """An OpenAI-compatible endpoint that stalls ``delay_s`` then fails."""

    delay_s = 0.0

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        time.sleep(type(self).delay_s)
        self.send_response(503)
        self.end_headers()
        self.wfile.write(b"llm unavailable")

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        self.do_POST()

    def log_message(self, *args):
        return


@contextlib.contextmanager
def _stub_llm_service(delay_s: float):
    handler = type("_StubLLM", (_StubLLMService,), {"delay_s": delay_s})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


async def _search(dispatcher, query, profiles, enhanced_query=None):
    enrichment = {"profiles": list(profiles)}
    if enhanced_query is not None:
        enrichment["enhanced_query"] = enhanced_query
    return await dispatcher._execute_search_task(
        query,
        TENANT_RETRIEVAL,
        top_k=10,
        enrichment=enrichment,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("answering_lm")
class TestBothSearchPathsRewriteTheQueryOnce:
    async def test_one_profile_and_an_ensemble_search_the_same_rewritten_query(
        self, retrieval_dispatcher, ensure_served_llms
    ):
        lm = _counting_test_lm()

        with dspy.context(lm=lm):
            single = await _search(
                retrieval_dispatcher, REWRITE_QUERY, RETRIEVAL_PROFILES[:1]
            )
            after_single = lm.calls
            ensemble = await _search(
                retrieval_dispatcher, REWRITE_QUERY, RETRIEVAL_PROFILES
            )

        assert (single["search_mode"], ensemble["search_mode"]) == (
            "single_profile",
            "ensemble",
        )
        assert (after_single, lm.calls - after_single) == (1, 1), (
            "one rewrite per search — never one per ensemble leg"
        )
        assert lm.requests[0] == lm.requests[1], (
            "the profile count must not change what the rewrite is asked"
        )
        for rewritten in (
            single["query_rewrite"]["enhanced_query"],
            ensemble["query_rewrite"]["enhanced_query"],
        ):
            assert rewritten != REWRITE_QUERY, "the rewrite left the query unchanged"
            assert rewritten == rewritten.strip() != ""
        assert (
            single["query_rewrite"]["degraded"],
            ensemble["query_rewrite"]["degraded"],
        ) == (None, None)
        assert [hit["id"] for hit in single["results"]] == [HARBOUR_ID, BEEKEEPING_ID]
        assert [hit["id"] for hit in ensemble["results"]] == [
            HARBOUR_ID,
            BEEKEEPING_ID,
        ]

    async def test_the_rewrite_costs_one_round_trip_on_either_path(
        self, retrieval_dispatcher, ensure_served_llms
    ):
        """What the rewrite costs each path, measured on this fixture."""
        timings = {}

        async def _timed(name, query, profiles, **kwargs):
            started = time.perf_counter()
            search = await _search(retrieval_dispatcher, query, profiles, **kwargs)
            timings[name] = time.perf_counter() - started
            assert [hit["id"] for hit in search["results"]] == [
                HARBOUR_ID,
                BEEKEEPING_ID,
            ]
            return search

        # A rewrite already made upstream is the cost of the search alone —
        # the ensemble's behaviour before it rewrote.
        await _timed(
            "one profile, rewrite skipped",
            REWRITE_QUERY_SINGLE_COST,
            RETRIEVAL_PROFILES[:1],
            enhanced_query=REWRITE_QUERY_SINGLE_COST,
        )
        await _timed(
            "ensemble, rewrite skipped",
            REWRITE_QUERY_ENSEMBLE_COST,
            RETRIEVAL_PROFILES,
            enhanced_query=REWRITE_QUERY_ENSEMBLE_COST,
        )
        # No LM to rewrite through: the rewrite path's cost without its round
        # trip (the tenant-instruction read it makes before the call).
        with dspy.context(lm=None):
            await _timed(
                "one profile, no rewrite LM",
                REWRITE_QUERY_NO_LM,
                RETRIEVAL_PROFILES[:1],
            )
        with dspy.context(lm=_counting_test_lm()):
            single = await _timed(
                "one profile, rewritten",
                REWRITE_QUERY_SINGLE_COST,
                RETRIEVAL_PROFILES[:1],
            )
            ensemble = await _timed(
                "ensemble, rewritten",
                REWRITE_QUERY_ENSEMBLE_COST,
                RETRIEVAL_PROFILES,
            )

        print(
            "\ngrounding search latency with the query rewrite (seconds)\n"
            + "\n".join(f"  {name:<28} {value:.3f}" for name, value in timings.items())
            + f"\n  rewrite budget: {GROUNDING_REWRITE_BUDGET_S}s of a "
            f"{SHIPPED_GROUNDING_BUDGET_S}s grounding budget"
        )

        assert single["query_rewrite"]["enhanced_query"] != REWRITE_QUERY_SINGLE_COST
        assert (
            ensemble["query_rewrite"]["enhanced_query"] != REWRITE_QUERY_ENSEMBLE_COST
        )
        assert max(timings.values()) < SHIPPED_GROUNDING_BUDGET_S, (
            f"every path fits the shipped budget: {timings}"
        )


@pytest.mark.asyncio
class TestTheRewriteIsEachTenantsOwnSwitch:
    async def test_concurrent_searches_rewrite_only_for_the_tenant_that_turned_it_on(
        self, retrieval_config_manager, retrieval_dispatcher, ensure_served_llms
    ):
        """Two tenants search the same query at once; only the one whose
        routing config turns the rewrite on asks the LM, and the other
        searches the query as asked."""
        lm = _counting_test_lm()
        barrier = asyncio.Barrier(2)

        async def search(tenant_id):
            await barrier.wait()
            return await retrieval_dispatcher._execute_search_task(
                REWRITE_QUERY,
                tenant_id,
                top_k=10,
                enrichment={"profiles": list(RETRIEVAL_PROFILES)},
            )

        _set_search_rewrite(retrieval_config_manager, TENANT_FANOUT, False)
        try:
            with dspy.context(lm=lm):
                rewritten, as_asked = await asyncio.gather(
                    search(TENANT_RETRIEVAL), search(TENANT_FANOUT)
                )
        finally:
            _set_search_rewrite(retrieval_config_manager, TENANT_FANOUT, True)

        assert lm.calls == 1
        assert as_asked["query_rewrite"] == {"enhanced_query": None, "degraded": None}
        assert (
            rewritten["query_rewrite"]["degraded"],
            rewritten["query_rewrite"]["enhanced_query"] not in (None, REWRITE_QUERY),
        ) == (None, True)
        assert [hit["id"] for hit in as_asked["results"]] == [
            HARBOUR_ID,
            BEEKEEPING_ID,
        ]
        assert [hit["id"] for hit in rewritten["results"]] == [
            HARBOUR_ID,
            BEEKEEPING_ID,
        ]


@pytest.mark.asyncio
class TestAFailedRewriteStillSearches:
    """The rewrite is best-effort: the search runs on the original query."""

    async def test_a_dead_rewrite_lm_searches_the_original_query(
        self, retrieval_dispatcher, seeded_corpus
    ):
        dead = dspy.LM(
            "openai/rewrite-lm",
            api_base=f"http://127.0.0.1:{_dead_port()}/v1",
            api_key="not-required",
            num_retries=0,
        )

        started = time.perf_counter()
        with dspy.context(lm=dead):
            grounding = await retrieval_dispatcher._resolve_answer_search_results(
                HARBOUR_QUERY, TENANT_RETRIEVAL, None, top_k=10
            )
        elapsed = time.perf_counter() - started

        assert grounding.degraded_query_rewrite == QUERY_REWRITE_FAILED
        assert grounding.state == GROUNDING_SEARCHED_DEGRADED
        assert grounding.degraded_profiles == ()
        assert _hit_ids(grounding) == [HARBOUR_ID, BEEKEEPING_ID]
        assert grounding.envelope() == {
            "state": GROUNDING_SEARCHED_DEGRADED,
            "modalities": [],
            "profiles": RETRIEVAL_PROFILES,
            "degraded_profiles": [],
            "degraded_query_rewrite": QUERY_REWRITE_FAILED,
            "undeployed_profiles": [],
            "result_count": len(CORPUS),
        }
        assert elapsed < SHIPPED_GROUNDING_BUDGET_S, (
            f"a dead rewrite LM took {elapsed:.2f}s of a "
            f"{SHIPPED_GROUNDING_BUDGET_S}s budget"
        )

    async def test_a_hung_rewrite_lm_returns_within_the_grounding_budget(
        self, retrieval_dispatcher, seeded_corpus
    ):
        with _stub_llm_service(delay_s=GROUNDING_REWRITE_BUDGET_S + 3) as stub:
            hung = dspy.LM(
                "openai/rewrite-lm",
                api_base=stub,
                api_key="not-required",
                num_retries=0,
            )
            started = time.perf_counter()
            with dspy.context(lm=hung):
                grounding = await retrieval_dispatcher._resolve_answer_search_results(
                    BEEKEEPING_QUERY, TENANT_RETRIEVAL, None, top_k=10
                )
            elapsed = time.perf_counter() - started

        assert grounding.degraded_query_rewrite == QUERY_REWRITE_TIMED_OUT
        assert grounding.state == GROUNDING_SEARCHED_DEGRADED
        assert _hit_ids(grounding) == [BEEKEEPING_ID, HARBOUR_ID]
        assert GROUNDING_REWRITE_BUDGET_S <= elapsed < SHIPPED_GROUNDING_BUDGET_S, (
            f"a hung rewrite returned in {elapsed:.2f}s against a "
            f"{GROUNDING_REWRITE_BUDGET_S}s rewrite budget inside a "
            f"{SHIPPED_GROUNDING_BUDGET_S}s grounding budget"
        )
