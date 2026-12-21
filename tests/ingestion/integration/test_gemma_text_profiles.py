"""The shipped text profiles on the served EmbeddingGemma 2.

Documents, transcripts and code go through the production embedding generator
into the tenant's schemas on a real Vespa, and the search route ranks them with
each profile's own default. The model is the cluster's.
"""

from __future__ import annotations

import json
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import numpy as np
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cogniverse_core.common.models.model_loaders import RemoteEmbeddingGemma2Loader
from cogniverse_core.common.models.semantic_embedder import get_semantic_embedder
from cogniverse_core.query.encoders import QueryEncoderFactory
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    EmbeddingGeneratorImpl,
)
from cogniverse_runtime.routers import search as search_router
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.requires_docker,
    pytest.mark.requires_inference("vllm_omni_embed"),
    pytest.mark.requires_inference("clap_embed"),
]

REPO = Path(__file__).resolve().parents[3]
SCHEMAS_DIR = REPO / "configs" / "schemas"
SHIPPED = json.loads((REPO / "configs" / "config.json").read_text())["backend"]

DOCUMENTS = "document_text_embeddinggemma2_sv"
AUDIO = "audio_clap_embeddinggemma2"
CODE = "code_embeddinggemma2_sv"
PROFILES = (DOCUMENTS, AUDIO, CODE)

DOCUMENT_TEXTS = {
    "snow_reel": (
        "The safety reel opens on the clip of a wall of snow sliding off the "
        "metal roof, because it shows the danger without anyone being hurt."
    ),
    "harbour_survey": (
        "The dredging survey recorded silt across the tidal basin and asks for "
        "sediment to be removed from the northern berth before winter."
    ),
    "hive_manual": (
        "Overwintering colonies need ventilated hives and candy board feeding, "
        "because opening a hive during frost chills the brood."
    ),
}
TRANSCRIPTS = {
    "roof_talk": "Every winter the snow slides off the roof and buries the path.",
    "harbour_talk": "The harbour master closed the northern berth for dredging.",
    "bee_talk": "I feed the bees a candy board once the frost sets in.",
}
CODE_CHUNKS = {
    "is_valid_address": (
        "def is_valid_address(text):\n"
        '    return re.fullmatch(r"[^@ ]+@[^@ ]+\\.[a-z]+", text) is not None\n'
    ),
    "tide_height": (
        "def tide_height(hours):\n"
        "    return MEAN + RANGE * math.sin(2 * math.pi * hours / 12.42)\n"
    ),
    "write_rows": (
        "def write_rows(connection, rows):\n"
        '    connection.executemany("insert into readings values (?, ?)", rows)\n'
        "    connection.commit()\n"
    ),
}
# Each question shares no telling word with the text it is about.
QUESTIONS = {
    DOCUMENTS: {
        "which footage did we choose to warn people about roofs": "snow_reel",
        "what must be cleared out of the port": "harbour_survey",
        "how do I keep my insects alive in the cold months": "hive_manual",
    },
    AUDIO: {
        "white stuff falling from a house": "roof_talk",
        "a quay shut for digging out mud": "harbour_talk",
        "giving insects sugar in the cold": "bee_talk",
    },
    CODE: {
        "check that an email is well formed": "is_valid_address",
        "how high is the sea at a given time": "tide_height",
        "store many records in a database": "write_rows",
    },
}


def _config_manager(shared_vespa, text_embedder_url: str):
    return make_config_manager(
        shared_vespa, inference_service_urls={"vllm_omni_embed": text_embedder_url}
    )


def _tone(path: Path, hz: float) -> Path:
    t = np.arange(16000) / 16000
    samples = (0.3 * np.sin(2 * np.pi * hz * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(samples.tobytes())
    return path


def _sources(profile: str, names, folder: Path) -> list[dict]:
    """What the pipeline hands the generator for each of ``names``."""
    if profile == DOCUMENTS:
        return [
            {
                "video_id": name,
                "document_files": [
                    {
                        "document_id": name,
                        "filename": f"{name}.md",
                        "path": f"/docs/{name}.md",
                        "document_type": "md",
                        "extracted_text": DOCUMENT_TEXTS[name],
                    }
                ],
            }
            for name in names
        ]
    if profile == AUDIO:
        return [
            {
                "video_id": name,
                "audio_files": [
                    {
                        "audio_id": name,
                        "filename": f"{name}.wav",
                        "path": str(_tone(folder / f"{name}.wav", 220.0 * (i + 1))),
                    }
                ],
                "transcript": {"full_text": TRANSCRIPTS[name], "segments": []},
            }
            for i, name in enumerate(names)
        ]
    return [
        {
            "video_id": "corpus",
            "code_files": [
                {
                    "document_id": name,
                    "path": f"src/{name}.py",
                    "extracted_text": CODE_CHUNKS[name],
                    "chunk_name": name,
                    "chunk_type": "function",
                    "language": "python",
                    "signature": CODE_CHUNKS[name].splitlines()[0],
                    "line_start": 1,
                    "line_end": 3,
                }
                for name in names
            ],
        }
    ]


def _ingest(shared_vespa, config_manager, tenant, profile, names, urls, folder):
    schema = SHIPPED["profiles"][profile]["schema_name"]
    deploy_tenant_schema(
        shared_vespa,
        tenant_id=tenant,
        base_schema_name=schema,
        config_manager=config_manager,
    )
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        name="vespa",
        tenant_id=tenant,
        config={
            "backend": {
                "url": "http://localhost",
                "port": shared_vespa["http_port"],
                "config_port": shared_vespa["config_port"],
            }
        },
        config_manager=config_manager,
        schema_loader=FilesystemSchemaLoader(SCHEMAS_DIR),
    )
    generator = EmbeddingGeneratorImpl(
        {
            **SHIPPED["profiles"][profile],
            "remote_inference_url": urls["text"],
            "acoustic_endpoint_url": urls["clap"],
        },
        backend_client=backend,
    )
    fed = 0
    for source in _sources(profile, names, folder):
        result = generator.generate_embeddings(source, folder)
        assert result.errors == []
        fed += result.documents_fed
    assert fed == len(names)


NAMES = {DOCUMENTS: DOCUMENT_TEXTS, AUDIO: TRANSCRIPTS, CODE: CODE_CHUNKS}


@pytest.fixture(scope="module")
def corpus(shared_vespa, text_embedder_url, remote_inference, tmp_path_factory):
    """Every source for one tenant; the first of each kind for another."""
    urls = {
        "text": text_embedder_url,
        "clap": remote_inference.resolve("clap_embed").base_url,
    }
    config_manager = _config_manager(shared_vespa, text_embedder_url)
    suffix = uuid.uuid4().hex[:8]
    tenant, other = f"gemmatext{suffix}:unit", f"gemmaother{suffix}:unit"
    for profile in PROFILES:
        names = list(NAMES[profile])
        folder = tmp_path_factory.mktemp("sources")
        _ingest(shared_vespa, config_manager, tenant, profile, names, urls, folder)
        _ingest(shared_vespa, config_manager, other, profile, names[:1], urls, folder)
    QueryEncoderFactory._encoder_cache.clear()
    try:
        yield {"tenant": tenant, "other": other, "config_manager": config_manager}
    finally:
        QueryEncoderFactory._encoder_cache.clear()


@pytest.fixture
def client(corpus):
    async def tenant_is_registered(_tenant_id: str) -> None:
        return None

    app = FastAPI()
    app.include_router(search_router.router, prefix="/search")
    app.dependency_overrides[search_router.get_config_manager_dependency] = lambda: (
        corpus["config_manager"]
    )
    app.dependency_overrides[search_router.get_schema_loader_dependency] = lambda: (
        FilesystemSchemaLoader(SCHEMAS_DIR)
    )
    with patch.object(search_router, "assert_tenant_exists", tenant_is_registered):
        with TestClient(app) as test_client:
            yield test_client


def _search(client, tenant: str, profile: str, query: str, **extra) -> list[str]:
    """The sources a search returns, best first."""
    response = client.post(
        "/search/",
        json={"query": query, "profile": profile, "tenant_id": tenant, **extra},
    )
    assert response.status_code == 200, response.text
    return [row["source_id"] for row in response.json()["results"]]


# The ranking that reads the text vector alone, by profile.
VECTOR_RANKING = {
    DOCUMENTS: "float_float",
    AUDIO: "semantic_float",
    CODE: "float_float",
}


@pytest.mark.parametrize("profile", PROFILES)
def test_a_question_finds_the_source_it_is_about(client, corpus, profile):
    best = {
        question: _search(
            client,
            corpus["tenant"],
            profile,
            question,
            strategy=VECTOR_RANKING[profile],
        )
        for question in QUESTIONS[profile]
    }

    assert {question: found[0] for question, found in best.items()} == QUESTIONS[
        profile
    ]
    assert {question: sorted(found) for question, found in best.items()} == {
        question: sorted(NAMES[profile]) for question in QUESTIONS[profile]
    }


@pytest.mark.parametrize("profile", [DOCUMENTS, CODE])
def test_the_default_ranking_finds_it_too(client, corpus, profile):
    assert {
        question: _search(client, corpus["tenant"], profile, question)[0]
        for question in QUESTIONS[profile]
    } == QUESTIONS[profile]


def _stored_vectors(shared_vespa, tenant: str, profile: str, field: str) -> dict:
    schema = schema_full_name(SHIPPED["profiles"][profile]["schema_name"], tenant)
    base = f"http://127.0.0.1:{shared_vespa['http_port']}"
    root = requests.post(
        f"{base}/search/",
        json={"yql": f"select * from {schema} where true", "hits": 50},
        timeout=30,
    ).json()["root"]
    assert "errors" not in root, root
    vectors = {}
    for hit in root["children"]:
        _, namespace, doctype, _, docid = hit["id"].split(":", 4)
        document = requests.get(
            f"{base}/document/v1/{namespace}/{doctype}/docid/{docid}",
            params={"format.tensors": "short-value"},
            timeout=30,
        )
        assert document.status_code == 200, document.text
        vectors[docid] = np.asarray(document.json()["fields"][field], dtype=np.float32)
    return vectors


@pytest.mark.parametrize(
    ("profile", "field", "doc_ids", "titles"),
    [
        (
            DOCUMENTS,
            "embedding",
            [f"{name}_{name}_w0000" for name in DOCUMENT_TEXTS],
            [f"{name}.md" for name in DOCUMENT_TEXTS],
        ),
        (
            AUDIO,
            "semantic_embedding",
            [f"{name}_{name}_w0000" for name in TRANSCRIPTS],
            [f"{name}.wav" for name in TRANSCRIPTS],
        ),
        (
            CODE,
            "embedding",
            [f"corpus_{name}_w0000" for name in CODE_CHUNKS],
            [f"{name}.py {name}" for name in CODE_CHUNKS],
        ),
    ],
    ids=["documents", "transcripts", "code"],
)
def test_the_stored_vector_is_the_models_for_the_titled_text(
    shared_vespa, corpus, text_embedder_url, profile, field, doc_ids, titles
):
    stored = _stored_vectors(shared_vespa, corpus["tenant"], profile, field)
    model, _ = RemoteEmbeddingGemma2Loader(
        "google/embeddinggemma-2",
        {"remote_inference_url": text_embedder_url, "modalities": ["text"]},
        _resolved_headers={},
    ).load_model()
    try:
        expected = model.encode(list(NAMES[profile].values()), titles=titles)
    finally:
        model._close()

    assert sorted(stored) == sorted(doc_ids)
    for doc_id, vector in zip(doc_ids, expected):
        assert stored[doc_id].shape == (768,)
        # A batch-mate changes the served vector in its last digits.
        assert float(stored[doc_id] @ vector) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("profile", PROFILES)
def test_another_tenants_sources_are_never_returned(client, corpus, profile):
    question = next(iter(QUESTIONS[profile]))

    assert (
        _search(
            client, corpus["other"], profile, question, strategy=VECTOR_RANKING[profile]
        )
        == list(NAMES[profile])[:1]
    )


def test_searches_of_every_profile_at_once_answer_as_they_do_alone(client, corpus):
    asked = [
        (profile, question) for profile in PROFILES for question in QUESTIONS[profile]
    ]
    barrier = Barrier(len(asked))

    def run(pair):
        profile, question = pair
        barrier.wait(timeout=60)
        return _search(
            client,
            corpus["tenant"],
            profile,
            question,
            strategy=VECTOR_RANKING[profile],
        )[0]

    with ThreadPoolExecutor(len(asked)) as pool:
        together = list(pool.map(run, asked))

    assert together == [QUESTIONS[profile][question] for profile, question in asked]


def test_text_past_the_served_window_is_cut_to_it_and_still_embedded(
    text_embedder_url, caplog
):
    """A memory or a page longer than the 8,192-token window is cut at its end
    by the server's own token count."""
    embedder = get_semantic_embedder(
        model_name="google/embeddinggemma-2", remote_url=text_embedder_url
    )
    opening = "The harbour survey asks for the northern berth to be dredged. "
    long_text = opening + "tide table entry seven " * 6000

    with caplog.at_level("WARNING"):
        [cut, short] = embedder.encode([long_text, opening * 3])

    assert (cut.shape, short.shape) == ((768,), (768,))
    assert float(np.linalg.norm(cut)) == pytest.approx(1.0, abs=1e-5)
    assert [
        "8192-token window" in record.getMessage()
        for record in caplog.records
        if "token window" in record.getMessage()
    ] == [True]
