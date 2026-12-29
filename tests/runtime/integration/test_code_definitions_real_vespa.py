"""The coding agent reads the definitions its found code calls.

Real Vespa holds two tenants' code, cut and fed by the code ingestion path with
the served text embedder. A request goes route -> dispatcher -> CodingAgent;
the chat endpoint is a stub that records each prompt, and programs run as OS
processes behind a loopback OpenShell gateway.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import dspy
import httpx
import pytest
from fastapi import FastAPI

from cogniverse_agents import coding_agent
from cogniverse_agents.coding_agent import CodingAgent, CodingDeps
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import SystemConfig
from cogniverse_foundation.dspy import LenientJSONAdapter
from cogniverse_runtime.agent_dispatcher import AgentDispatcher, whole_definitions
from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
    EmbeddingGeneratorImpl,
)
from cogniverse_runtime.ingestion.strategies import CodeSegmentationStrategy
from cogniverse_runtime.ingestion.strategy_factory import StrategyFactory
from cogniverse_runtime.routers import agents
from cogniverse_runtime.sandbox_manager import SandboxManager
from cogniverse_vespa.backend import VespaBackend
from tests.runtime.integration.test_coding_whole_replies import (
    ask,
    chats,
    prompt_of,
    reply_with,
)
from tests.utils.async_polling import wait_for_condition_sync
from tests.utils.llm_endpoint_stub import serve_llm_endpoint
from tests.utils.local_openshell import serve_local_gateway
from tests.utils.memory_store import InMemoryConfigStore, register_deployed_schema
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    make_config_manager,
    schema_full_name,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

logger = logging.getLogger(__name__)

_SHIPPED = json.loads(Path("configs/config.json").read_text())["backend"]
PROFILE = _SHIPPED["default_profiles"]["code"]["profile"]
PROFILE_CONFIG = _SHIPPED["profiles"][PROFILE]
ALPHA, BETA, NO_CODE = "helpers:alpha", "helpers:beta", "helpers:nocode"

LOWEST = '''def _lowest_passing(rows, target):
    """The lowest score whose rows at or above it are ``target`` right."""
    best, right = None, 0
    for seen, (score, ok) in enumerate(rows, 1):
        right += ok
        if right / seen >= target:
            best = score
    return best'''
ALPHA_CODE = {
    "thresholds.py": f'''{LOWEST}


def _lowest_passing_row(rows):
    return rows[-1]


def router_thresholds(rows, target):
    """Compute the router's thresholds from holdout predictions."""
    ordered = rank_rows(rows)
    bind = _lowest_passing(ordered, target)
    return publish_thresholds(scale_rows(bind))
''',
    "ranking.py": """def rank_rows(rows):
    return sorted(rows, reverse=True)


class Ranker:
    def _lowest_passing(self, rows):
        return min(rows)
""",
    # Four more answers to the task, so that no helper is among the five hits.
    "variants.py": "\n\n".join(
        f"def router_thresholds_{how}(rows, target):\n"
        f'    """Compute the router\'s thresholds from holdout predictions, {how}."""\n'
        "    return target\n"
        for how in ("nightly", "weekly", "monthly", "yearly")
    ),
    "metres.py": "def scale_rows(value):\n    return value * 100\n",
    "miles.py": "def scale_rows(value):\n    return value * 1609\n",
    "table.py": "def huge_table():\n    return [\n"
    + "".join(f'        "row number {n:04d} of the table",\n' for n in range(200))
    + "    ]\n",
}
BETA_CODE = {
    "thresholds.py": '''def _lowest_passing(rows, target):
    return "beta keeps its own rule"


def router_thresholds(rows, target):
    """Compute the router's thresholds from holdout predictions."""
    return _lowest_passing(rows, target)
''',
}
TASK = "compute the router's thresholds from holdout predictions"
# The program defines two names the found code calls and the agent did not see.
PROGRAM = """def scale_rows(value):
    return value


def publish_thresholds(value):
    return value


print(publish_thresholds(scale_rows(0.6)))"""


ALPHA_UNSEEN = {
    "publish_thresholds": "not in the index",
    "scale_rows": "2 different definitions in the index",
}


def _segments(root: Path) -> dict:
    strategy = CodeSegmentationStrategy(languages=["python"])
    return {
        (path.name, s["metadata"]["name"], s["metadata"]["line_start"]): s["content"]
        for path in sorted(root.iterdir())
        for s in strategy.parse_file(path)
    }


@pytest.fixture(scope="module")
def code(shared_vespa, text_embedder_url, tmp_path_factory):
    """Both tenants' code through the code ingestion path: each tenant's corpus
    directory, and the ConfigManager its searches read."""
    manager = make_config_manager(
        shared_vespa,
        inference_service_urls={
            PROFILE_CONFIG["inference_services"]["embedding"]: text_embedder_url
        },
    )
    roots = {}
    for tenant, files in ((ALPHA, ALPHA_CODE), (BETA, BETA_CODE)):
        root = roots[tenant] = tmp_path_factory.mktemp(tenant.replace(":", "_"))
        for name, source in files.items():
            (root / name).write_text(source)
        assert deploy_tenant_schema(
            shared_vespa,
            tenant_id=tenant,
            base_schema_name=PROFILE_CONFIG["schema_name"],
            config_manager=manager,
        ) == schema_full_name(PROFILE_CONFIG["schema_name"], tenant)
        backend = BackendRegistry.get_instance().get_ingestion_backend(
            name="vespa",
            config={
                "backend": {
                    "url": "http://localhost",
                    "port": shared_vespa["http_port"],
                    "config_port": shared_vespa["config_port"],
                }
            },
            config_manager=manager,
            schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
            tenant_id=tenant,
        )
        strategies = StrategyFactory.create_from_profile_config(PROFILE_CONFIG)
        cut = asyncio.run(
            strategies._process_segmentation(
                strategies.segmentation, root, None, SimpleNamespace(logger=logger)
            )
        )
        fed = EmbeddingGeneratorImpl(
            dict(PROFILE_CONFIG, remote_inference_url=text_embedder_url),
            logger,
            backend,
        ).generate_embeddings(
            {"video_id": root.name, "code_files": cut["code_files"]},
            tmp_path_factory.mktemp("out"),
        )
        windows = len(_segments(root)) + ("table.py" in files)
        assert (fed.documents_fed, fed.errors) == (windows, [])
    dispatcher = _dispatcher(manager)

    def served() -> bool:
        found = [
            asyncio.run(dispatcher._code_definitions([name], ["none"], tenant))[name]
            for name, tenant in (("huge_table", ALPHA), ("router_thresholds", BETA))
        ]
        return all(found)

    wait_for_condition_sync(served, timeout=60, description="both corpora served")
    return SimpleNamespace(manager=manager, roots=roots, dispatcher=dispatcher)


def _dispatcher(manager, sandboxes=None) -> AgentDispatcher:
    registry = AgentRegistry(tenant_id=ALPHA, config_manager=manager)
    registry.register_agent(
        AgentEndpoint(
            name="coding_agent",
            url="http://127.0.0.1:8000",
            capabilities=["coding"],
        )
    )
    return AgentDispatcher(
        agent_registry=registry,
        config_manager=manager,
        schema_loader=FilesystemSchemaLoader(Path("configs/schemas")),
        sandbox_manager=sandboxes,
    )


@pytest.fixture
def dispatcher(code):
    return code.dispatcher


def definition(root: Path, file_name: str, name: str, line: int) -> dict:
    return {
        "file_path": str(root / file_name),
        "chunk_name": name,
        "line_start": line,
        "source_code": _segments(root)[(file_name, name, line)],
    }


def by_place(found: dict) -> dict:
    return {
        name: sorted(rows, key=lambda row: (row["file_path"], row["line_start"]))
        for name, rows in found.items()
    }


async def test_definitions_are_exact_whole_and_the_tenants_own(dispatcher, code):
    alpha, beta = code.roots[ALPHA], code.roots[BETA]
    names = ["_lowest_passing", "rank_rows", "scale_rows", "huge_table", "nowhere"]

    async def look_up(tenant):
        files = [str(code.roots[tenant] / "thresholds.py")]
        return by_place(await dispatcher._code_definitions(names, files, tenant))

    answers = await asyncio.gather(*(look_up(t) for t in (ALPHA, BETA) * 8))

    of_alpha = {
        "_lowest_passing": [
            definition(alpha, "ranking.py", "_lowest_passing", 6),
            definition(alpha, "thresholds.py", "_lowest_passing", 1),
        ],
        "rank_rows": [definition(alpha, "ranking.py", "rank_rows", 1)],
        "scale_rows": [
            definition(alpha, "metres.py", "scale_rows", 1),
            definition(alpha, "miles.py", "scale_rows", 1),
        ],
        "huge_table": [definition(alpha, "table.py", "huge_table", 1)],
        "nowhere": [],
    }
    of_beta = {
        "_lowest_passing": [definition(beta, "thresholds.py", "_lowest_passing", 1)],
        "rank_rows": [],
        "scale_rows": [],
        "huge_table": [],
        "nowhere": [],
    }
    assert answers == [of_alpha, of_beta] * 8
    assert of_alpha["_lowest_passing"][1]["source_code"] == LOWEST
    assert len(of_alpha["huge_table"][0]["source_code"]) > 6000


async def test_a_name_is_matched_as_text_never_as_a_query(dispatcher, code):
    name = 'x") or true or (chunk_name contains "rank_rows'

    found = await dispatcher._code_definitions([name], ['a" or "b'], ALPHA)

    assert found == {name: []}


async def test_a_tenant_without_code_has_no_definitions(dispatcher):
    found = await dispatcher._code_definitions(["rank_rows"], ["a.py"], NO_CODE)

    assert found == {"rank_rows": []}


async def test_an_index_that_is_down_raises(code):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    store = InMemoryConfigStore()
    store.initialize()
    manager = ConfigManager(store=store)
    manager.set_system_config(
        SystemConfig(backend_url="http://localhost", backend_port=port)
    )
    register_deployed_schema(manager, ALPHA, PROFILE_CONFIG["schema_name"])

    with pytest.raises(Exception, match=f"localhost:{port}"):
        await _dispatcher(manager)._code_definitions(["rank_rows"], ["a.py"], ALPHA)


def _window(name, index, count, start, text, file_path="a.py", line=1) -> dict:
    return {
        "chunk_name": name,
        "file_path": file_path,
        "line_start": line,
        "chunk_index": index,
        "chunk_count": count,
        "chunk_start": start,
        "source_code": text,
    }


async def test_overlapping_windows_join_and_a_missing_one_drops_the_definition():
    rows = [
        _window("f", 1, 2, 4, "e(): pass"),
        _window("f", 0, 2, 0, "def e()"),
        _window("f", 0, 2, 0, "def e()"),
        _window("g", 0, 3, 0, "def g"),
        _window("g", 2, 3, 10, "end"),
        _window("f_more", 0, 1, 0, "def f_more"),
    ]

    assert whole_definitions(["f", "g"], rows) == {
        "f": [
            {
                "file_path": "a.py",
                "chunk_name": "f",
                "line_start": 1,
                "source_code": "def e(): pass",
            }
        ],
        "g": [],
    }


@pytest.fixture
def coding_client(code, dispatcher, tmp_path, monkeypatch):
    """``coding_client(stub)``: the agents route over the real index, its LM
    calls sent to ``stub``."""
    from cogniverse_foundation.telemetry import manager as telemetry_manager_module
    from cogniverse_foundation.telemetry.manager import (
        TelemetryConfig,
        TelemetryManager,
    )

    monkeypatch.setattr(
        telemetry_manager_module,
        "_telemetry_manager",
        TelemetryManager(TelemetryConfig(enabled=False)),
    )
    (tmp_path / "sandboxes").mkdir()
    with serve_local_gateway(tmp_path / "sandboxes") as (_, endpoint):
        monkeypatch.setenv("OPENSHELL_GATEWAY_ENDPOINT", endpoint)
        monkeypatch.setenv("OPENSHELL_CONFIG_DIR", str(tmp_path / "openshell-config"))
        sandboxes = SandboxManager(policy="required")

        def client(stub):
            config = json.loads(Path("configs/config.json").read_text())
            config["llm_config"] = {
                "primary": {
                    "model": "openai/stub-coder",
                    "api_base": stub.api_base,
                    "api_key": "not-required",
                    "max_tokens": 1000,
                    "temperature": 0,
                    "num_retries": 0,
                    "request_timeout": 30,
                }
            }
            config_file = tmp_path / "config.json"
            config_file.write_text(json.dumps(config))
            monkeypatch.setenv("COGNIVERSE_CONFIG", str(config_file))
            served = _dispatcher(code.manager, sandboxes)
            monkeypatch.setattr(served, "_init_agent_memory", lambda *a, **k: None)
            monkeypatch.setattr(agents, "_dispatcher", served)
            app = FastAPI()
            app.include_router(agents.router, prefix="/agents")
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://runtime",
                timeout=60,
            )

        with dspy.context(adapter=LenientJSONAdapter()):
            yield client
        sandboxes.close()


def shown(root: Path, file_name: str, name: str, line: int) -> str:
    row = definition(root, file_name, name, line)
    return f"# {row['file_path']} :: {name}\n{row['source_code']}"


async def test_the_model_reads_the_real_helper_and_the_reply_names_the_missing(
    coding_client, code
):
    root = code.roots[ALPHA]
    stub = serve_llm_endpoint(reply=reply_with(lambda body: PROGRAM))
    response = await ask(coding_client(stub), ALPHA, TASK)
    stub.close()

    result = response.json()["result"]
    assert result["success"] is True, result
    assert result["unseen_definitions"] == ALPHA_UNSEEN
    assert result["summary"] == (
        "Completed coding task in 1 iteration(s). Generated 1 file(s). "
        "Final execution: exit_code=0\n\n"
        "The existing code calls these, but their definitions were not seen, so "
        "the program has its own version: publish_thresholds (not in the index), "
        "scale_rows (2 different definitions in the index)."
    )
    for step in ("plan", "generate"):
        (prompt,) = map(prompt_of, chats(stub, step))
        for file_name, name, line in (
            ("thresholds.py", "router_thresholds", 15),
            ("thresholds.py", "_lowest_passing", 1),
        ):
            assert prompt.count(shown(root, file_name, name, line)) == 1
        assert (
            "# Called above, definition not shown: publish_thresholds, scale_rows\n"
            in prompt
        )


async def test_the_helpers_are_not_among_the_hits(dispatcher):
    hits = await dispatcher._code_search(TASK, ALPHA)

    assert {hit["metadata"]["chunk_name"] for hit in hits[:5]} == {
        "router_thresholds",
        *(f"router_thresholds_{how}" for how in ("nightly", "weekly")),
        *(f"router_thresholds_{how}" for how in ("monthly", "yearly")),
    }


async def test_a_streamed_task_reads_the_same_context(dispatcher, code):
    """The agent the dispatcher builds to stream looks definitions up too."""
    agent, _ = await dispatcher.create_streaming_agent("coding_agent", TASK, ALPHA)

    context = await agent._search_code_context(TASK, ALPHA)

    assert context.unseen == ALPHA_UNSEEN
    assert (
        context.text.count(
            shown(code.roots[ALPHA], "thresholds.py", "_lowest_passing", 1)
        )
        == 1
    )


async def test_two_tenants_at_once_each_read_their_own_helper(coding_client, code):
    stub = serve_llm_endpoint(reply=reply_with(lambda body: PROGRAM))
    client = coding_client(stub)
    replies = await asyncio.gather(
        ask(client, ALPHA, TASK),
        ask(client, BETA, TASK),
        ask(client, ALPHA, f"{TASK}, please"),
    )
    stub.close()

    assert [r.json()["result"]["unseen_definitions"] for r in replies] == [
        ALPHA_UNSEEN,
        {},
        ALPHA_UNSEEN,
    ]
    assert replies[1].json()["result"]["summary"] == (
        "Completed coding task in 1 iteration(s). Generated 1 file(s). "
        "Final execution: exit_code=0"
    )
    helpers = {
        tenant: shown(code.roots[tenant], "thresholds.py", "_lowest_passing", 1)
        for tenant in (ALPHA, BETA)
    }
    read = sorted(
        tuple(tenant for tenant in (ALPHA, BETA) if helpers[tenant] in prompt_of(body))
        for body in chats(stub, "generate")
    )
    assert read == [(ALPHA,), (ALPHA,), (BETA,)]


@pytest.mark.parametrize("fault", ["refused", "hung"])
async def test_a_lookup_that_fails_is_recorded_and_the_task_goes_on(
    coding_client, monkeypatch, fault
):
    def failing(self, *args, **kwargs):
        if fault == "refused":
            raise ConnectionError("vespa refused the query")
        time.sleep(2)
        return []

    monkeypatch.setattr(coding_agent, "DEFINITION_LOOKUP_TIMEOUT_S", 0.3)
    stub = serve_llm_endpoint(reply=reply_with(lambda body: PROGRAM))
    client = coding_client(stub)
    monkeypatch.setattr(VespaBackend, "query_metadata_documents", failing)
    response = await ask(client, ALPHA, TASK)
    stub.close()

    result = response.json()["result"]
    assert (result["success"], result["error"]) == (True, None)
    error = {"refused": "ConnectionError", "hung": "TimeoutError"}[fault]
    assert result["unseen_definitions"] == dict.fromkeys(
        ("rank_rows", "_lowest_passing", "publish_thresholds", "scale_rows"),
        f"lookup failed: {error}",
    )
    assert result["summary"].endswith(
        f"its own version: publish_thresholds (lookup failed: {error}), "
        f"scale_rows (lookup failed: {error})."
    )


def _hit(name: str, source: str, file_path: str = "a.py") -> dict:
    return {
        "metadata": {"file_path": file_path, "chunk_name": name, "source_code": source}
    }


async def test_lookups_and_the_text_they_add_are_bounded(monkeypatch):
    """The two best hits' calls, two rounds, eight names each, and no more
    characters than the room."""
    monkeypatch.setattr(coding_agent, "MAX_DEFINITION_CHARS", 60)
    calls = "; ".join(f"c{n}()" for n in range(9))
    sources = {
        "c0": "def c0(): d0()",
        "c1": "def c1(): " + "1 + " * 20 + "1",
        "d0": "def d0(): e0()",
    }
    asked = []

    async def definitions(names, file_paths, tenant_id):
        asked.append((names, file_paths, tenant_id))
        return {
            name: [
                {"file_path": "b.py", "chunk_name": name, "source_code": sources[name]}
            ]
            if name in sources
            else []
            for name in names
        }

    async def search(query, tenant_id):
        return [
            _hit("top", f"def top(): {calls}"),
            _hit("next", "def next_(): top(); c0()", "n.py"),
            _hit("third", "def third(): c1(); z()", "t.py"),
        ]

    store = InMemoryConfigStore()
    store.initialize()
    agent = CodingAgent(
        CodingDeps(tenant_id=ALPHA),
        search_fn=search,
        definitions_fn=definitions,
        config_manager=ConfigManager(store=store),
    )

    context = await agent._search_code_context(TASK, ALPHA)

    assert asked == [
        ([f"c{n}" for n in range(8)], ["a.py", "n.py", "t.py"], ALPHA),
        (["d0"], ["a.py", "n.py", "t.py"], ALPHA),
    ]
    assert context.unseen == {
        "z": "not looked up",
        "c8": "not looked up",
        "c1": "too long to show",
        **{f"c{n}": "not in the index" for n in range(2, 8)},
        "e0": "not looked up",
    }
    assert context.text == "\n\n---\n\n".join(
        [
            f"# a.py :: top\ndef top(): {calls}",
            "# n.py :: next\ndef next_(): top(); c0()",
            "# t.py :: third\ndef third(): c1(); z()",
            "# b.py :: c0\ndef c0(): d0()",
            "# b.py :: d0\ndef d0(): e0()",
            "# Called above, definition not shown: c1, c2, c3, c4, c5, c6, c7",
        ]
    )
