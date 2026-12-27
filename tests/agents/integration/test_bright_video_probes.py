"""BRIGHT-shaped video probes through the gateway's own path.

30 hand-curated reasoning-intensive queries, each with a video of 30-second
chunks whose text is engineered: the chunks of the ground-truth range say
what the query asks for, the others say something neutral, and six rows
carry a decoy chunk just above the range holding the range's text three
times over.
Every chunk is embedded by the cluster's EmbeddingGemma 2 service and fed
through the tenant's ingestion backend into a Vespa this module owns.

Each query is sent through ``AgentDispatcher._execute_gateway_task`` with
the served router, GLiNER, embedder and LM: the gateway routes it, the
tenant's video profile is searched, and a query the gateway judges complex
is planned and answered. A probe counts when the first result is its video
at a chunk of its range. The counted probes are locked against recordings
(``RECORD_GOLDEN=1`` records them).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.common.models.model_loaders import (
    SEGMENT_EMBED_TIMEOUT_S,
    ModelLoaderFactory,
)
from cogniverse_core.common.tenant_utils import canonical_tenant_id
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    SystemConfig,
)
from cogniverse_foundation.config.utils import get_config
from cogniverse_runtime.admin import tenant_manager
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_sdk.document import ContentType, Document, ProcessingStatus
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.runtime.integration.test_wiki_beside_routed_search import (
    _adapter,
    _wait_for_documents,
)
from tests.utils.vespa_docker import VespaDockerManager

logger = logging.getLogger(__name__)

pytestmark = [pytest.mark.integration, pytest.mark.no_shared_memory_vespa]


_REPO_ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = _REPO_ROOT / "data" / "testset" / "evaluation" / "bright_video_probes.csv"
GOLDEN_DIR = Path(__file__).parent / "goldens"
RECORD_GOLDEN = os.environ.get("RECORD_GOLDEN") == "1"
SCHEMAS_DIR = _REPO_ROOT / "configs" / "schemas"
_SHIPPED = json.loads((_REPO_ROOT / "configs" / "config.json").read_text())
_PROFILES = _SHIPPED["backend"]["profiles"]
BRIGHT_PROFILE = _SHIPPED["backend"]["default_profiles"]["video"]["profile"]
BRIGHT_SCHEMA = _PROFILES[BRIGHT_PROFILE]["schema_name"]
OMNI_SERVICE = _PROFILES[BRIGHT_PROFILE]["inference_services"]["embedding"]
_SERVICE_URLS = {
    service: "http://inference.invalid"
    for data in _PROFILES.values()
    for service in [(data.get("inference_services") or {}).get("embedding")]
    if service
}
BRIGHT_TENANT_ID = "bright:probes"

# The probes the recording counts: those whose first result is their video
# at a chunk of its range. The golden pins in
# tests/agents/unit/test_integration_goldens.py read them from here.
BRIGHT_RECALL_AT_1 = 30
BRIGHT_RECALL_BY_TYPE = {
    "causal": 6,
    "contradiction": 4,
    "counterfactual": 5,
    "lateral": 7,
    "temporal": 8,
}


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, default=str)


def assert_golden_json(actual: Any, name: str) -> None:
    path = GOLDEN_DIR / name
    actual_json = _canonical_json(actual)
    if RECORD_GOLDEN:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual_json + "\n")
        return
    if not path.exists():
        pytest.fail(
            f"Golden file missing: {path}. Re-run with RECORD_GOLDEN=1 to record."
        )
    expected = path.read_text().rstrip("\n")
    assert actual_json == expected, (
        f"Golden mismatch for {name}\n--- expected ---\n{expected}\n"
        f"--- actual ---\n{actual_json}"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _segment_in_range(segment_id: str, segment_id_range: str) -> bool:
    """Inclusive substring/membership check against a ``seg_X:seg_Y`` range."""
    if not segment_id or not segment_id_range:
        return False
    if ":" not in segment_id_range:
        return segment_id == segment_id_range
    start_token, end_token = segment_id_range.split(":", 1)

    # Tokens of the form ``seg_<int>``; compare numerically when possible.
    def _idx(tok: str) -> int:
        try:
            return int(tok.split("_")[-1])
        except (ValueError, IndexError):
            return -1

    seg_idx = _idx(segment_id)
    s_idx = _idx(start_token)
    e_idx = _idx(end_token)
    if seg_idx < 0 or s_idx < 0 or e_idx < 0:
        return False
    return s_idx <= seg_idx <= e_idx


def _parse_range(seg_range: str) -> Tuple[int, int]:
    """Parse ``seg_X:seg_Y`` to ``(X, Y)`` (inclusive)."""
    a, b = seg_range.split(":", 1)
    return int(a.rsplit("_", 1)[-1]), int(b.rsplit("_", 1)[-1])


# ---------------------------------------------------------------------------
# Corpus engineering — per-row segment texts
# ---------------------------------------------------------------------------

# The rows whose video carries a decoy chunk just above the range.
_DECOY_QUERY_IDS = frozenset(
    {"bright_q11", "bright_q14", "bright_q17", "bright_q19", "bright_q21", "bright_q29"}
)


def _engineer_segments(
    query_id: str,
    query: str,
    segment_id_range: str,
    reasoning_type: str,
) -> List[Dict[str, Any]]:
    """The chunks of one probe's video.

    The video spans chunks 1 to the end of the range plus two (at least
    six). Every chunk of the range carries the text that says what the
    query asks for, the others a neutral text. A decoy row's chunk just
    above the range is the range's text three times over.
    """
    start, end = _parse_range(segment_id_range)
    last_seg = max(end + 2, 6)

    matching_text = _matching_text_for(query_id, query, reasoning_type)
    neutral_text = _neutral_text_for(query_id, reasoning_type)
    decoy_text = _decoy_text_for(query_id, query)

    docs: List[Dict[str, Any]] = []
    has_decoy = query_id in _DECOY_QUERY_IDS
    for seg_idx in range(1, last_seg + 1):
        in_range = start <= seg_idx <= end
        if in_range:
            # All in-range segments carry full keyword payload so any of
            # them can win top-1; the ``_segment_in_range``
            # check only cares that top-1 lands SOMEWHERE in the range.
            transcript = matching_text["transcript"]
            description = matching_text["description"]
        else:
            if has_decoy and seg_idx == end + 1:
                # One decoy segment immediately above the range — keyword
                # overlap engineered to outscore the in-range segments.
                transcript = decoy_text["transcript"]
                description = decoy_text["description"]
            else:
                transcript = neutral_text["transcript"]
                description = neutral_text["description"]
        docs.append(
            {
                "id": f"{query_id}_seg_{seg_idx}",
                "video_id": query_id,
                "segment_id": seg_idx,
                "video_title": f"Bright probe {query_id} ({reasoning_type})",
                "audio_transcript": transcript,
                "segment_description": description,
                "start_time": float(seg_idx - 1) * 5.0,
                "end_time": float(seg_idx) * 5.0,
            }
        )
    return docs


# What the chunks of each probe's range say: a transcript that states what
# the query asks for, and a description that paraphrases it.
_MATCHING_TEXT: Dict[str, Dict[str, str]] = {
    "bright_q1": {
        "transcript": (
            "Earlier the instructor said this skill works one way, but now "
            "the video shows the teacher contradicts that and teaches a "
            "completely different approach."
        ),
        "description": (
            "Teacher contradicts the earlier claim about how the skill "
            "works and teaches a new method."
        ),
    },
    "bright_q2": {
        "transcript": (
            "The person takes the device apart, then uses a small tool to "
            "repair it before reassembling everything carefully."
        ),
        "description": ("Using a tool to repair the device after taking it apart."),
    },
    "bright_q3": {
        "transcript": (
            "The activity demonstrated here requires the same equipment "
            "used in snowboarding, including the board and bindings."
        ),
        "description": ("Activity that requires the same equipment as snowboarding."),
    },
    "bright_q4": {
        "transcript": (
            "Rain stopped the outdoor activity, so the host moved indoors "
            "to continue the demonstration safely."
        ),
        "description": (
            "Rain stopped the outdoor activity and the host moved indoors."
        ),
    },
    "bright_q5": {
        "transcript": (
            "The cook claims olive oil is the best fat, then proceeds to "
            "fry the food in butter instead of using olive oil."
        ),
        "description": ("Cook claims olive oil is best then fries in butter instead."),
    },
    "bright_q6": {
        "transcript": (
            "The climber would have summited the peak today if they had "
            "brought warmer gloves; the cold forced an early retreat."
        ),
        "description": ("Climber would have summited if they had warmer gloves."),
    },
    "bright_q7": {
        "transcript": (
            "The activity demonstrated is similar to figure skating but "
            "performed without any ice — choreography on a wooden floor."
        ),
        "description": "Activity similar to figure skating but without ice.",
    },
    "bright_q8": {
        "transcript": (
            "The dough rose beautifully because the yeast was activated "
            "in warm water before being added to the flour mixture."
        ),
        "description": ("Dough rose because the yeast was activated in warm water."),
    },
    "bright_q9": {
        "transcript": (
            "The painter first mixes blue and yellow paint on the palette, "
            "then carefully shows the resulting green stroke on canvas."
        ),
        "description": (
            "Painter mixes blue and yellow before showing the green stroke."
        ),
    },
    "bright_q10": {
        "transcript": (
            "The dog would have caught the frisbee mid-air if the wind "
            "had not gusted suddenly and pushed it out of reach."
        ),
        "description": (
            "Dog would have caught the frisbee if the wind had not gusted."
        ),
    },
    "bright_q11": {
        "transcript": (
            "The cyclist falls onto the road because the chain slips off "
            "the rear gear during a hard pedal stroke."
        ),
        "description": "Cyclist falls because the chain slips off the gear.",
    },
    "bright_q12": {
        "transcript": (
            "The magician first shows the empty hat to the audience, then "
            "reaches in and pulls a live rabbit out triumphantly."
        ),
        "description": (
            "Magician shows the empty hat first then pulls the rabbit out."
        ),
    },
    "bright_q13": {
        "transcript": (
            "The activity demonstrated uses the same balance skill as "
            "surfing but the performer is on land rather than water."
        ),
        "description": ("Activity uses the same balance skill as surfing but on land."),
    },
    "bright_q14": {
        "transcript": (
            "The host says raw eggs are perfectly safe to eat, then in "
            "the next breath warns the audience about salmonella risk."
        ),
        "description": (
            "Host says raw eggs are safe then warns about salmonella next."
        ),
    },
    "bright_q15": {
        "transcript": (
            "The runner would have won the race today if the shoe lace "
            "had not come undone during the final straight."
        ),
        "description": ("Runner would have won if the shoe lace had not come undone."),
    },
    "bright_q16": {
        "transcript": (
            "Someone sharpens the kitchen knife on a steel rod before "
            "slicing a ripe tomato cleanly into thin wedges."
        ),
        "description": ("Sharpens the knife before slicing the tomato cleanly."),
    },
    "bright_q17": {
        "transcript": (
            "The activity demonstrated rhymes with the rhythm of drumming, "
            "matching every beat with a coordinated body movement."
        ),
        "description": ("Activity rhymes with the rhythm of drumming."),
    },
    "bright_q18": {
        "transcript": (
            "The bread burned in the oven because the temperature was "
            "set far too high for the recommended baking time."
        ),
        "description": ("Bread burned because the oven was set too high."),
    },
    "bright_q19": {
        "transcript": (
            "The team would have won the championship if the goalie had "
            "stayed in position during the final penalty kick."
        ),
        "description": ("Team would have won if the goalie had stayed in position."),
    },
    "bright_q20": {
        "transcript": (
            "The gardener plants the new seeds into the bed only after "
            "tilling the soil thoroughly with a hand cultivator."
        ),
        "description": ("Gardener plants the seeds after tilling the soil thoroughly."),
    },
    "bright_q21": {
        "transcript": (
            "The activity demonstrated uses the same hand grip as kayaking, "
            "though the tool in use here is a different paddle entirely."
        ),
        "description": (
            "Activity uses the same hand grip as kayaking but with a different tool."
        ),
    },
    "bright_q22": {
        "transcript": (
            "The speaker first introduces the climate topic to the audience, "
            "then cites melting glaciers as evidence later in the talk."
        ),
        "description": (
            "Speaker introduces the topic then cites melting glaciers later."
        ),
    },
    "bright_q23": {
        "transcript": (
            "The car would have started easily this morning if the battery "
            "had been properly charged overnight before the trip."
        ),
        "description": ("Car would have started if the battery had been charged."),
    },
    "bright_q24": {
        "transcript": (
            "The smoke alarm went off loudly because the toast burned to a "
            "crisp in the toaster on the kitchen counter."
        ),
        "description": ("Smoke alarm went off because of burnt toast in the kitchen."),
    },
    "bright_q25": {
        "transcript": (
            "The wood is cut to size on the bench before being assembled "
            "piece by piece into a sturdy wooden chair."
        ),
        "description": ("Wood was cut to size before being assembled into a chair."),
    },
    "bright_q26": {
        "transcript": (
            "The activity demonstrated has the same footwork pattern as "
            "boxing, with quick lateral shuffles and pivot steps."
        ),
        "description": ("Activity has the same footwork pattern as boxing."),
    },
    "bright_q27": {
        "transcript": (
            "The kite flew higher and higher because the wind picked up "
            "suddenly over the open field, lifting the line taut."
        ),
        "description": ("Kite flew higher because the wind picked up over the field."),
    },
    "bright_q28": {
        "transcript": (
            "The host claims sugar is unhealthy and warns the audience, "
            "then bakes a sugary cake on camera in the next segment."
        ),
        "description": ("Host claims sugar is unhealthy then bakes a sugary cake."),
    },
    "bright_q29": {
        "transcript": (
            "The runner takes a steady breath at the bend, then accelerates "
            "hard for the final sprint to the finish line."
        ),
        "description": ("Runner takes a breath then accelerates for the final sprint."),
    },
    "bright_q30": {
        "transcript": (
            "The activity demonstrated mirrors the wrist flick used in "
            "casting a fishing rod over a calm river bank."
        ),
        "description": (
            "Activity mirrors the wrist flick used in casting a fishing rod."
        ),
    },
}


def _matching_text_for(
    query_id: str, query: str, reasoning_type: str
) -> Dict[str, str]:
    return _MATCHING_TEXT[query_id]


def _neutral_text_for(query_id: str, reasoning_type: str) -> Dict[str, str]:
    """Out-of-range filler text on a topic no query asks about, keyed by
    the query id so every video's filler differs."""
    return {
        "transcript": (
            f"Studio recap of episode {query_id}: intro music plays over the "
            "credits while the host waves at the camera. No specific topic."
        ),
        "description": f"Generic studio recap segment for {query_id}.",
    }


def _decoy_text_for(query_id: str, query: str) -> Dict[str, str]:
    """The decoy chunk's text: the range's text three times over, which a
    ranking by term frequency puts above the range."""
    base = _MATCHING_TEXT[query_id]
    return {
        "transcript": " ".join([base["transcript"]] * 3),
        "description": " ".join([base["description"]] * 3),
    }


# ---------------------------------------------------------------------------
# Collection-time CSV shape checks (always run)
# ---------------------------------------------------------------------------


class TestBrightVideoProbesShape:
    """CSV shape + reasoning-type distribution."""

    def test_csv_shape(self):
        """30 rows, exactly the four required columns."""
        if not CSV_PATH.exists():
            pytest.fail(f"bright_video_probes.csv missing at {CSV_PATH}")
        df = pd.read_csv(CSV_PATH)
        assert len(df) == 30, f"Expected 30 rows, got {len(df)}"
        assert list(df.columns) == [
            "query",
            "video_id",
            "segment_id_range",
            "reasoning_type",
        ], f"Columns mismatch: {list(df.columns)}"

    def test_reasoning_type_distribution(self):
        """Distribution byte-equal to the locked spec."""
        df = pd.read_csv(CSV_PATH)
        dist = dict(df["reasoning_type"].value_counts().sort_index())
        # Coerce numpy ints to python ints for clean dict-equality.
        dist = {k: int(v) for k, v in dist.items()}
        assert dist == {
            "causal": 6,
            "contradiction": 4,
            "counterfactual": 5,
            "lateral": 7,
            "temporal": 8,
        }, f"Distribution mismatch: {dist}"

    def test_engineered_corpus_shape(self):
        """The corpus is 250 chunks: 136 of a range, 108 neutral, and one
        decoy just above the range in each of six videos."""
        kinds = {"range": 0, "neutral": 0}
        decoys = []
        for row in _probe_rows():
            start, end = _parse_range(row["segment_id_range"])
            matching = _MATCHING_TEXT[row["query_id"]]["transcript"]
            for chunk in _engineer_segments(
                query_id=row["query_id"],
                query=row["query"],
                segment_id_range=row["segment_id_range"],
                reasoning_type=row["reasoning_type"],
            ):
                in_range = start <= chunk["segment_id"] <= end
                if chunk["audio_transcript"] == matching:
                    assert in_range, (row["query_id"], chunk["segment_id"])
                    kinds["range"] += 1
                elif chunk["audio_transcript"] == " ".join([matching] * 3):
                    decoys.append((chunk["video_id"], chunk["segment_id"] - end))
                else:
                    assert not in_range, (row["query_id"], chunk["segment_id"])
                    kinds["neutral"] += 1
        assert kinds == {"range": 136, "neutral": 108}
        assert decoys == [(query_id, 1) for query_id in sorted(_DECOY_QUERY_IDS)]


# ---------------------------------------------------------------------------
# The tenant, its corpus and its dispatcher
# ---------------------------------------------------------------------------


def _probe_rows() -> List[Dict[str, str]]:
    df = pd.read_csv(CSV_PATH).sort_values("video_id").reset_index(drop=True)
    return [
        {
            "query_id": str(row["video_id"]),
            "query": str(row["query"]),
            "video_id": str(row["video_id"]),
            "segment_id_range": str(row["segment_id_range"]),
            "reasoning_type": str(row["reasoning_type"]),
        }
        for _, row in df.iterrows()
    ]


def _chunk_documents(rows: List[Dict[str, str]], embedder) -> List[Document]:
    """Every engineered chunk as the Document ingestion feeds, its text
    embedded once per distinct text."""
    vectors: Dict[str, np.ndarray] = {}

    def vector_of(text: str) -> np.ndarray:
        if text not in vectors:
            vectors[text] = np.asarray(
                embedder.client.embed_messages(
                    [{"type": "text", "text": text}],
                    timeout=SEGMENT_EMBED_TIMEOUT_S,
                    retried=True,
                )
            ).reshape(-1)
        return vectors[text]

    documents = []
    for row in rows:
        for chunk in _engineer_segments(
            query_id=row["query_id"],
            query=row["query"],
            segment_id_range=row["segment_id_range"],
            reasoning_type=row["reasoning_type"],
        ):
            document = Document(
                id=chunk["id"],
                content_type=ContentType.VIDEO,
                content_id=chunk["video_id"],
                status=ProcessingStatus.COMPLETED,
            )
            document.add_embedding(
                "embedding",
                vector_of(
                    f"{chunk['segment_description']} {chunk['audio_transcript']}"
                ),
                {"type": "float", "raw": True},
            )
            document.add_metadata("video_id", chunk["video_id"])
            document.add_metadata("video_title", chunk["video_title"])
            document.add_metadata(
                "source_url", f"s3://corpus/videos/{chunk['video_id']}.mp4"
            )
            document.add_metadata("segment_index", chunk["segment_id"])
            document.add_metadata("start_time", chunk["start_time"])
            document.add_metadata("end_time", chunk["end_time"])
            document.add_metadata("description", chunk["segment_description"])
            document.add_metadata("audio_transcript", chunk["audio_transcript"])
            documents.append(document)
    return documents


@pytest.fixture(scope="module")
def probe_vespa():
    """A Vespa this module owns, carrying the metadata schemas."""
    from cogniverse_vespa.metadata_schemas import (
        create_adapter_registry_schema,
        create_config_metadata_schema,
        create_organization_metadata_schema,
        create_tenant_metadata_schema,
    )
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager
    from tests.conftest import _shared_vespa_application_package

    manager = VespaDockerManager()
    info = manager.start_container(f"bright-probes-{uuid.uuid4().hex}")
    try:
        manager.wait_for_config_ready(info)
        package = _shared_vespa_application_package(
            [
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
                create_config_metadata_schema(),
                create_adapter_registry_schema(),
            ]
        )
        VespaSchemaManager(
            backend_endpoint="http://localhost", backend_port=info["config_port"]
        )._deploy_package(lambda: package)
        manager.wait_for_application_ready(info)
        yield info
    finally:
        manager.stop_container(info)


@pytest.fixture(scope="module")
def probe_telemetry():
    """A telemetry manager that exports nothing, for the module's requests."""
    import cogniverse_foundation.telemetry.manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.config import TelemetryConfig
    from cogniverse_foundation.telemetry.manager import TelemetryManager

    installed = None
    if telemetry_manager_module._telemetry_manager is None:
        TelemetryManager.reset()
        installed = TelemetryManager(TelemetryConfig(enabled=False))
        telemetry_manager_module._telemetry_manager = installed
    yield
    if (
        installed is not None
        and telemetry_manager_module._telemetry_manager is installed
    ):
        telemetry_manager_module._telemetry_manager = None


@pytest.fixture(scope="module")
def probe_dispatcher(
    probe_vespa, probe_telemetry, remote_inference, ensure_served_llms
):
    """A dispatcher serving the shipped enabled agents to the probe tenant,
    whose video profile holds the engineered corpus."""
    from cogniverse_agents.adapter_loader import ActiveAdapterResolver
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_runtime.ingestion.processors.embedding_generator.backend_factory import (
        BackendFactory,
    )
    from cogniverse_runtime.main import preload_served_context_windows
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore
    from tests.fixtures.llm import wait_for_test_lm_to_answer

    http_port = probe_vespa["http_port"]
    omni = remote_inference.resolve(OMNI_SERVICE)
    BackendRegistry.clear_instances()
    config_manager = ConfigManager(
        store=VespaConfigStore(backend_url="http://localhost", backend_port=http_port)
    )
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=http_port,
            inference_service_urls={
                **_SERVICE_URLS,
                OMNI_SERVICE: omni.base_url,
                "gliclass": remote_inference.resolve("gliclass").base_url,
                "gliner": remote_inference.resolve("gliner").base_url,
            },
        )
    )
    schema_loader = FilesystemSchemaLoader(SCHEMAS_DIR)
    previous = (tenant_manager._config_manager, tenant_manager._schema_loader)
    tenant_manager.set_config_manager(config_manager)
    tenant_manager.set_schema_loader(schema_loader)
    adapters = AdapterRegistry(
        store=VespaAdapterStore(backend_url="http://localhost", backend_port=http_port)
    )
    try:
        profile = _PROFILES[BRIGHT_PROFILE]
        config_manager.add_backend_profile(
            BackendProfileConfig.from_dict(BRIGHT_PROFILE, profile),
            tenant_id=BRIGHT_TENANT_ID,
        )
        backend = BackendFactory.create(
            "vespa",
            BRIGHT_TENANT_ID,
            {},
            config_manager=config_manager,
            schema_loader=schema_loader,
        )
        backend.schema_registry.deploy_schemas(BRIGHT_TENANT_ID, [BRIGHT_SCHEMA])
        embedder = ModelLoaderFactory.create_loader(
            profile["embedding_model"],
            {
                "model_loader": profile["model_loader"],
                "remote_inference_url": omni.base_url,
                "modalities": profile["modalities"],
            },
            _resolved_headers=omni.headers,
        ).load_model()[0]
        documents = _chunk_documents(_probe_rows(), embedder)
        fed = backend.ingest_documents(documents, BRIGHT_SCHEMA)
        assert (fed["success_count"], fed["failed_documents"]) == (len(documents), [])
        safe = canonical_tenant_id(BRIGHT_TENANT_ID).replace(":", "_")
        _wait_for_documents(http_port, f"{BRIGHT_SCHEMA}_{safe}", len(documents))
        _adapter(adapters, BRIGHT_TENANT_ID)

        wait_for_test_lm_to_answer()
        preload_served_context_windows(
            get_config(
                tenant_id=BRIGHT_TENANT_ID, config_manager=config_manager
            ).get_llm_config(),
            config_manager.get_system_config().inference_service_urls,
        )
        registry = AgentRegistry(
            tenant_id=BRIGHT_TENANT_ID, config_manager=config_manager
        )
        for name, entry in _SHIPPED["agents"].items():
            if entry.get("enabled", True):
                registry.register_agent(
                    AgentEndpoint(
                        name=name,
                        url=entry["url"],
                        capabilities=list(entry["capabilities"]),
                        modalities=list(entry.get("modalities", [])),
                        streams_answer_tokens=entry.get("streams_answer_tokens", False),
                    )
                )
        dispatcher = AgentDispatcher(
            agent_registry=registry,
            config_manager=config_manager,
            schema_loader=schema_loader,
        )
        dispatcher._adapter_resolver = ActiveAdapterResolver(
            registry_factory=lambda: adapters, ttl_s=0.0
        )
        yield dispatcher
    finally:
        tenant_manager.set_config_manager(previous[0])
        tenant_manager.set_schema_loader(previous[1])
        BackendRegistry.clear_instances()


def _first_result(reply: Dict[str, Any]) -> Tuple[str, str]:
    """The video and chunk of a reply's first result, empty when it found
    nothing. The chunks of a range carry one text and so one vector: which
    of them stands for the video is not defined, only that it is one of
    them."""
    if not reply["results"]:
        return "", ""
    metadata = reply["results"][0]["metadata"]
    return str(metadata["video_id"]), str(metadata["segment_id"])


@pytest.fixture(scope="module")
def probe_runs(probe_dispatcher, tmp_path_factory) -> Dict[str, Dict[str, Any]]:
    """Each probe sent through the gateway once, in the order of its id."""

    async def run_all() -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for row in _probe_rows():
            reply = await probe_dispatcher._execute_gateway_task(
                row["query"], {}, BRIGHT_TENANT_ID
            )
            video_id, segment_id = _first_result(reply)
            out[row["query_id"]] = {
                "top1_video_id": video_id,
                "top1_segment_id": segment_id,
                "complexity": reply["gateway"]["complexity"],
                "routed_to": reply["gateway"]["routed_to"],
                "plan": (reply.get("plan") or {}).get("status"),
                "found": [
                    (hit["metadata"]["video_id"], hit["metadata"]["segment_id"])
                    for hit in reply["results"][:5]
                ],
            }
        return out

    loop = asyncio.new_event_loop()
    try:
        runs = loop.run_until_complete(run_all())
    finally:
        loop.close()
    (tmp_path_factory.mktemp("bright-probes") / "runs.json").write_text(
        _canonical_json(runs)
    )
    return runs


def _found_in_range(row: Dict[str, str], run: Dict[str, Any]) -> bool:
    return run["top1_video_id"] == row["video_id"] and _segment_in_range(
        run["top1_segment_id"], row["segment_id_range"]
    )


@pytest.mark.requires_lm
class TestBrightVideoProbesThroughTheGateway:
    """What the gateway's reply puts first for each BRIGHT probe."""

    def test_per_query_recall_at_1(self, probe_runs):
        """The probes whose first result is their video at a chunk of its
        range are exactly the recorded ones."""
        correct_ids = sorted(
            row["query_id"]
            for row in _probe_rows()
            if _found_in_range(row, probe_runs[row["query_id"]])
        )
        assert len(correct_ids) == BRIGHT_RECALL_AT_1, (
            f"Expected recall@1 == {BRIGHT_RECALL_AT_1}, got "
            f"{len(correct_ids)}: {correct_ids}"
        )
        assert_golden_json(correct_ids, "bright_probes_correct_ids.json")

    def test_per_reasoning_type_recall_at_1(self, probe_runs):
        """Recall per reasoning type equals the recorded distribution."""
        per_type = {key: 0 for key in BRIGHT_RECALL_BY_TYPE}
        for row in _probe_rows():
            if _found_in_range(row, probe_runs[row["query_id"]]):
                per_type[row["reasoning_type"]] += 1
        assert per_type == BRIGHT_RECALL_BY_TYPE

    def test_baseline_lock(self, probe_runs):
        """Recall@1 equals the recorded baseline."""
        baseline_path = GOLDEN_DIR / "bright_probes_baseline.json"
        current_correct = sum(
            _found_in_range(row, probe_runs[row["query_id"]]) for row in _probe_rows()
        )
        if RECORD_GOLDEN:
            payload = {
                "correct_at_1": current_correct,
                "delta_to_target": 0,
                "note": (
                    "Recorded from a full BRIGHT-corpus run through the "
                    "gateway. delta_to_target=0 means later runs must "
                    "reproduce this exact recall@1."
                ),
            }
            baseline_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n"
            )
            return
        baseline = json.loads(baseline_path.read_text())
        assert current_correct - int(baseline["correct_at_1"]) == int(
            baseline["delta_to_target"]
        ), (current_correct, baseline)

    @pytest.mark.parametrize(
        "query_id,golden",
        [
            pytest.param("bright_q1", "bright_q1.json", id="bright_q1"),
            pytest.param("bright_q5", "bright_q5.json", id="bright_q5"),
            pytest.param("bright_q12", "bright_q12.json", id="bright_q12"),
            pytest.param("bright_q24", "bright_q24.json", id="bright_q24"),
        ],
    )
    def test_per_query_first_result(self, query_id, golden, probe_runs):
        """The first result of each sentinel probe equals its recording."""
        run = probe_runs[query_id]
        row = next(row for row in _probe_rows() if row["query_id"] == query_id)
        assert_golden_json(
            {
                "query_id": query_id,
                "top1_video_id": run["top1_video_id"],
                "top1_in_range": _segment_in_range(
                    run["top1_segment_id"], row["segment_id_range"]
                ),
            },
            golden,
        )
