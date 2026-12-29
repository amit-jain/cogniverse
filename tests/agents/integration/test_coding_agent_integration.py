"""
Integration test for CodingAgent.

Tests the full coding agent pipeline: DSPy planning + code generation +
sandboxed execution + output evaluation. Uses the configured LM and real
OpenShell sandbox (started/destroyed per test module).

Requires: the configured LM endpoint, openshell CLI, Docker.
"""

import asyncio
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from cogniverse_agents.coding_agent import validate_file_name
from cogniverse_runtime.sandbox_manager import SandboxManager, SandboxPolicy
from tests.agents.integration.conftest import skip_if_no_lm

_SANDBOX_TENANT = "prodfixagents:coding"


async def _sandbox_exec_async(manager, command, timeout_seconds):
    """Run one command in a fresh task sandbox and return its result dict."""
    async with manager.task_session("coding_agent", _SANDBOX_TENANT) as session:
        return await session.exec(command, timeout_seconds=timeout_seconds)


def _sandbox_exec(manager, command, timeout_seconds):
    """Synchronous caller for `_sandbox_exec_async` (module fixture setup)."""
    return asyncio.run(_sandbox_exec_async(manager, command, timeout_seconds))


def _memory_config_manager():
    """The injected ConfigManager every agent constructor requires."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


pytestmark = pytest.mark.integration

logger = logging.getLogger(__name__)


class TestCodingAgentUnit:
    """Unit-level tests that verify CodingAgent wiring without infrastructure."""

    def test_coding_agent_instantiation(self):
        """CodingAgent can be instantiated with minimal deps."""
        from cogniverse_agents.coding_agent import (
            CodingAgent,
            CodingDeps,
        )

        deps = CodingDeps(tenant_id="test")
        agent = CodingAgent(deps=deps, config_manager=_memory_config_manager())

        assert agent.agent_name == "coding_agent"
        assert "coding" in agent.capabilities

    def test_coding_input_validation(self):
        """CodingInput validates required fields."""
        from cogniverse_agents.coding_agent import CodingInput

        inp = CodingInput(task="Write a hello world function", tenant_id="test:unit")
        assert inp.task == "Write a hello world function"
        assert inp.language == "python"
        assert inp.max_iterations == 5

    def test_coding_output_schema(self):
        """CodingOutput has expected fields."""
        from cogniverse_agents.coding_agent import CodingOutput

        out = CodingOutput(
            plan="Step 1: write function",
            code_changes=[{"file_path": "test.py", "content": "print('hi')"}],
            execution_results=[{"exit_code": 0, "stdout": "hi"}],
            summary="Done",
            iterations_used=1,
            files_modified=["test.py"],
        )
        dumped = out.model_dump()
        assert dumped["plan"] == "Step 1: write function"
        assert len(dumped["code_changes"]) == 1
        assert dumped["iterations_used"] == 1

    def test_coding_agent_schema_export(self):
        """CodingAgent exports valid JSON schemas."""
        from cogniverse_agents.coding_agent import CodingAgent

        input_schema = CodingAgent.get_input_schema()
        output_schema = CodingAgent.get_output_schema()

        assert "task" in input_schema["properties"]
        assert "plan" in output_schema["properties"]
        assert "code_changes" in output_schema["properties"]

    def test_coding_deps_accepts_sandbox_manager(self):
        """CodingDeps can hold a sandbox_manager reference."""
        from cogniverse_agents.coding_agent import CodingDeps

        deps = CodingDeps(tenant_id="test", sandbox_manager="mock_manager")
        assert deps.sandbox_manager == "mock_manager"

    def test_dspy_signatures_defined(self):
        """DSPy signatures are importable and have expected fields."""
        from cogniverse_agents.coding_agent import (
            CodeGenerationSignature,
            OutputEvaluationSignature,
            TaskPlanningSignature,
        )

        # DSPy Signatures expose fields via model_fields (Pydantic)
        planning_fields = set(TaskPlanningSignature.model_fields.keys())
        assert "task" in planning_fields
        assert "plan" in planning_fields

        gen_fields = set(CodeGenerationSignature.model_fields.keys())
        assert "code" in gen_fields
        assert list(CodeGenerationSignature.output_fields) == [
            "decisions",
            "file_name",
            "code",
        ]
        assert "file_extension" in CodeGenerationSignature.input_fields

        eval_fields = set(OutputEvaluationSignature.model_fields.keys())
        assert "is_successful" in eval_fields
        assert "feedback" in eval_fields


class TestCodingAgentDispatchWiring:
    """Test that the coding agent is properly wired in the dispatcher."""

    def test_config_loader_has_coding_agent(self):
        """ConfigLoader knows about coding_agent."""
        from cogniverse_runtime.config_loader import ConfigLoader

        assert "coding_agent" in ConfigLoader.AGENT_CLASSES

    def test_config_json_has_coding_agent(self):
        """config.json has coding_agent entry."""
        import json
        from pathlib import Path

        config_path = Path(__file__).resolve().parents[3] / "configs" / "config.json"
        with open(config_path) as f:
            config = json.load(f)

        assert "coding_agent" in config["agents"]
        assert config["agents"]["coding_agent"]["enabled"] is True

    def test_config_json_has_code_profile(self):
        """config.json has code_lateon_mv profile."""
        import json
        from pathlib import Path

        config_path = Path(__file__).resolve().parents[3] / "configs" / "config.json"
        with open(config_path) as f:
            config = json.load(f)

        profiles = config["backend"]["profiles"]
        assert "code_lateon_mv" in profiles

        profile = profiles["code_lateon_mv"]
        assert profile["type"] == "code"
        assert profile["embedding_model"] == "lightonai/LateOn-Code-edge"
        assert profile["model_loader"] == "colbert"
        assert (
            profile["strategies"]["segmentation"]["class"] == "CodeSegmentationStrategy"
        )
        assert (
            profile["strategies"]["embedding"]["class"] == "CodeTextEmbeddingStrategy"
        )
        assert profile["schema_config"]["embedding_dim"] == 48
        assert profile["schema_config"]["binary_dim"] == 6
        assert profile["schema_config"]["num_patches"] == 2048


CODING_GW_NAME = "cogniverse-coding-test-gw"
CODING_GW_PORT = 19091

CODE_PROFILE = json.loads(Path("configs/config.json").read_text())["backend"][
    "default_profiles"
]["code"]["profile"]
CODE_TENANT = "codingctx:codingctx"
NO_CODE_TENANT = "codingnone:codingnone"
CONTEXT_QUERY = "validate an email address with a regular expression"

# Source files the code index is built from, ingested through the code
# ingestion path. Fixed here so the context the agent receives is exact.
CODE_CORPUS = {
    "email_check.py": (
        "import re\n"
        "\n"
        'EMAIL_PATTERN = re.compile(r"^[\\w.+-]+@[\\w-]+\\.[\\w.-]+$")\n'
        "\n"
        "\n"
        "def validate_email(address):\n"
        '    """Return True when the address matches the email pattern."""\n'
        "    return bool(EMAIL_PATTERN.match(address))\n"
    ),
    "ledger.py": (
        "class Ledger:\n"
        '    """Running account balance built from posted amounts."""\n'
        "\n"
        "    def __init__(self):\n"
        "        self.entries = []\n"
        "\n"
        "    def post(self, amount):\n"
        "        self.entries.append(amount)\n"
        "\n"
        "    def balance(self):\n"
        "        return sum(self.entries)\n"
    ),
    "tides.py": (
        "def parse_tide_table(text):\n"
        '    """Split a tide table into rows of (time, height) fields."""\n'
        "    return [line.split() for line in text.splitlines() if line.strip()]\n"
        "\n"
        "\n"
        "def tide_height_at(rows, hour):\n"
        '    """Height recorded for the given hour, or None."""\n'
        "    for time, height in rows:\n"
        "        if int(time) == hour:\n"
        "            return float(height)\n"
        "    return None\n"
    ),
}

# (file, chunk) of every chunk the corpus parses into, in parse order.
CODE_CHUNKS = [
    ("email_check.py", "EMAIL_PATTERN"),
    ("email_check.py", "validate_email"),
    ("ledger.py", "Ledger"),
    ("ledger.py", "__init__"),
    ("ledger.py", "post"),
    ("ledger.py", "balance"),
    ("tides.py", "parse_tide_table"),
    ("tides.py", "tide_height_at"),
]

# The code search's ranking of every chunk for CONTEXT_QUERY and for the
# email-validation coding task.
CONTEXT_RANKING = [
    ("email_check.py", "validate_email"),
    ("email_check.py", "EMAIL_PATTERN"),
    ("ledger.py", "__init__"),
    ("tides.py", "parse_tide_table"),
    ("ledger.py", "Ledger"),
    ("ledger.py", "post"),
    ("ledger.py", "balance"),
    ("tides.py", "tide_height_at"),
]
EMAIL_TASK_RANKING = [
    ("email_check.py", "validate_email"),
    ("email_check.py", "EMAIL_PATTERN"),
    ("ledger.py", "__init__"),
    ("tides.py", "parse_tide_table"),
    ("ledger.py", "Ledger"),
    ("ledger.py", "post"),
    ("ledger.py", "balance"),
    ("tides.py", "tide_height_at"),
]


@pytest.fixture(scope="module")
def coding_test_gateway(tmp_path_factory):
    """Start this module's OpenShell gateway in a private config root.

    ``XDG_CONFIG_HOME`` is pointed at that root for the module so the SDK
    resolves ``CODING_GW_NAME`` there; the host's own registrations and
    active-gateway pointer stay byte-identical across the module.
    """
    from tests.agents.integration.conftest import OpenShellTestGateway

    host_active = Path.home() / ".config" / "openshell" / "active_gateway"
    host_active_before = host_active.read_bytes() if host_active.exists() else None
    config_home = tmp_path_factory.mktemp("openshell-config")
    gateway = OpenShellTestGateway(CODING_GW_NAME, CODING_GW_PORT, config_home)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("XDG_CONFIG_HOME", str(config_home))
        mp.delenv("OPENSHELL_GATEWAY", raising=False)
        mp.delenv("OPENSHELL_GATEWAY_ENDPOINT", raising=False)
        gateway.start()
        try:
            assert json.loads(gateway.metadata_path.read_text()) == {
                "name": CODING_GW_NAME,
                "gateway_endpoint": f"https://127.0.0.1:{CODING_GW_PORT}",
                "is_remote": False,
                "gateway_port": CODING_GW_PORT,
            }
            host_active_after = (
                host_active.read_bytes() if host_active.exists() else None
            )
            assert host_active_after == host_active_before
            yield gateway
        finally:
            gateway.destroy()
    host_active_final = host_active.read_bytes() if host_active.exists() else None
    assert host_active_final == host_active_before


@pytest.fixture(scope="module")
def coding_sandbox(coding_test_gateway):
    """A SandboxManager on this module's gateway, proven by a canary exec."""
    sandbox = SandboxManager(
        policy_dir="configs/agent_policies",
        cluster=CODING_GW_NAME,
        policy=SandboxPolicy.REQUIRED,
    )
    try:
        canary = _sandbox_exec(sandbox, ["echo", "gateway-ready"], timeout_seconds=60)
        assert canary == {
            "stdout": "gateway-ready\n",
            "stderr": "",
            "exit_code": 0,
        }, f"sandbox canary failed: {canary}"
        yield sandbox
    finally:
        sandbox.close()


@pytest.fixture(scope="module")
def code_corpus_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("code_corpus")
    for name, source in CODE_CORPUS.items():
        (root / name).write_text(source)
    return root


def _chunk_source(corpus_dir: Path, name: str, chunk: str) -> str:
    """The chunk's source text as the code segmenter cuts it from the corpus."""
    from cogniverse_runtime.ingestion.strategies import CodeSegmentationStrategy

    segments = CodeSegmentationStrategy(languages=["python"]).parse_file(
        corpus_dir / name
    )
    (content,) = [s["content"] for s in segments if s["metadata"]["name"] == chunk]
    return content


def _index_code(vespa_with_schema, text_embedder_url, corpus_dir, tenant_id, out_dir):
    """Put ``corpus_dir`` in ``tenant_id``'s code index by the code ingestion
    path; the chunk rows, once Vespa serves them all.

    The corpus directory goes through the profile's own segmentation
    (``StrategyFactory`` → the ``code_file`` processor) and its chunks through
    ``EmbeddingGeneratorImpl`` with the served text embedder, fed by the
    tenant's ingestion backend into the schema of its default code profile.
    """
    import requests

    from cogniverse_runtime.ingestion.processors.embedding_generator.embedding_generator_impl import (
        EmbeddingGeneratorImpl,
    )
    from cogniverse_runtime.ingestion.strategy_factory import StrategyFactory
    from tests.utils.async_polling import wait_for_condition_sync
    from tests.utils.vespa_test_helpers import schema_full_name

    base_url = vespa_with_schema["base_url"]
    manager = vespa_with_schema["manager"]
    backend = manager.get_backend_via_registry(
        tenant_id=tenant_id,
        config_manager=manager.config_manager,
        backend_type="ingestion",
    )
    schema_name = backend.schema_registry.deploy_schema(
        tenant_id=tenant_id, base_schema_name=CODE_PROFILE, force=True
    )
    assert schema_name == schema_full_name(CODE_PROFILE, tenant_id)

    profile = json.loads(Path("configs/config.json").read_text())["backend"][
        "profiles"
    ][CODE_PROFILE]
    strategy_set = StrategyFactory.create_from_profile_config(profile)
    segmentation = asyncio.run(
        strategy_set._process_segmentation(
            strategy_set.segmentation,
            corpus_dir,
            None,
            SimpleNamespace(logger=logger),
        )
    )
    code_files = segmentation["code_files"]
    result = EmbeddingGeneratorImpl(
        dict(profile, remote_inference_url=text_embedder_url), logger, backend
    ).generate_embeddings(
        {"video_id": corpus_dir.name, "code_files": code_files}, out_dir
    )
    assert (
        result.total_documents,
        result.documents_processed,
        result.documents_fed,
        result.errors,
    ) == (len(code_files), len(code_files), len(code_files), [])

    expected_ids = sorted(row["document_id"] for row in code_files)

    def indexed():
        response = requests.post(
            f"{base_url}/search/",
            json={
                "yql": f"select code_id from {schema_name} where true",
                "hits": 50,
                "model.restrict": schema_name,
            },
            timeout=10,
        )
        children = response.json()["root"].get("children", [])
        return sorted(hit["fields"]["code_id"] for hit in children) == expected_ids

    wait_for_condition_sync(
        indexed, timeout=60, description=f"{schema_name} holds the corpus"
    )
    return code_files


@pytest.fixture(scope="module")
def code_index(text_embedder_url, vespa_with_schema, code_corpus_dir, tmp_path_factory):
    """``CODE_TENANT``'s code index, and the agent dispatcher whose code search
    the coding agent runs."""
    from cogniverse_core.registries.agent_registry import AgentRegistry
    from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
    from cogniverse_runtime.agent_dispatcher import AgentDispatcher

    config_manager = vespa_with_schema["manager"].config_manager
    code_files = _index_code(
        vespa_with_schema,
        text_embedder_url,
        code_corpus_dir,
        CODE_TENANT,
        tmp_path_factory.mktemp("code_index_out"),
    )
    assert [
        (Path(row["path"]).name, row["chunk_name"]) for row in code_files
    ] == CODE_CHUNKS

    system = config_manager.get_system_config()
    system.inference_service_urls = {
        **system.inference_service_urls,
        "vllm_omni_embed": text_embedder_url,
    }
    config_manager.set_system_config(system)

    dispatcher = AgentDispatcher(
        AgentRegistry(tenant_id=CODE_TENANT, config_manager=config_manager),
        config_manager,
        FilesystemSchemaLoader(Path("configs/schemas")),
    )
    return {
        "dispatcher": dispatcher,
        "corpus_dir": code_corpus_dir,
        "document_ids": {
            (Path(row["path"]).name, row["chunk_name"]): (
                f"{code_corpus_dir.name}_{row['document_id']}_w0000"
            )
            for row in code_files
        },
    }


@pytest.fixture(scope="module")
def code_search_infra(code_index, coding_sandbox):
    return {**code_index, "sandbox": coding_sandbox}


def _expected_context(corpus_dir: Path, chunks) -> str:
    """The code context ``_search_code_context`` builds from ranked chunks."""
    return "\n\n---\n\n".join(
        f"# {corpus_dir / name} :: {chunk}\n{_chunk_source(corpus_dir, name, chunk)}"
        for name, chunk in chunks
    )


def _assert_single_solution(result, max_iterations: int) -> dict:
    """Pin the shape CodingAgent persists for a task that ends in a passing run."""
    assert result.iterations_used in range(1, max_iterations + 1)
    assert len(result.execution_results) == result.iterations_used
    final = result.execution_results[-1]
    assert set(final) == {"stdout", "stderr", "exit_code", "command", "success"}
    assert final["exit_code"] == 0, f"final run failed: {final}"
    assert final["success"] is True
    assert result.summary == (
        f"Completed coding task in {result.iterations_used} iteration(s). "
        "Generated 1 file(s). Final execution: exit_code=0"
    )
    (change,) = result.code_changes
    assert set(change) == {"file_path", "content", "change_type"}
    assert change["change_type"] == "create"
    workspace, file_name = os.path.split(change["file_path"])
    assert os.path.basename(workspace).startswith("coding_")
    assert validate_file_name(file_name, "python") == file_name
    assert final["command"] == f"python {change['file_path']}"
    assert result.files_modified == [change["file_path"]]
    return change


def _dead_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class TestCodeContextFromIndexedCode:
    """The coding agent's code context comes from the tenant's indexed code
    through the dispatcher's code search (SearchService over the
    default code profile),
    the path production builds the coding agent with."""

    @pytest.mark.asyncio
    async def test_code_search_ranks_the_tenants_indexed_chunks(self, code_index):
        hits = await code_index["dispatcher"]._code_search(CONTEXT_QUERY, CODE_TENANT)

        assert [
            (Path(hit["metadata"]["file_path"]).name, hit["metadata"]["chunk_name"])
            for hit in hits
        ] == CONTEXT_RANKING
        assert [hit["document_id"] for hit in hits] == [
            code_index["document_ids"][chunk] for chunk in CONTEXT_RANKING
        ]
        assert [hit["metadata"]["source_code"] for hit in hits] == [
            _chunk_source(code_index["corpus_dir"], name, chunk)
            for name, chunk in CONTEXT_RANKING
        ]
        scores = [hit["score"] for hit in hits]
        assert scores == sorted(scores, reverse=True)
        assert len(set(scores)) == len(scores)

    @pytest.mark.asyncio
    async def test_coding_agent_context_carries_ranked_files_and_sources(
        self, code_index
    ):
        from cogniverse_agents.coding_agent import CodingAgent, CodingDeps

        agent = CodingAgent(
            deps=CodingDeps(tenant_id=CODE_TENANT),
            search_fn=code_index["dispatcher"]._code_search,
            config_manager=_memory_config_manager(),
        )

        context = await agent._search_code_context(CONTEXT_QUERY, CODE_TENANT)

        assert context.text == _expected_context(
            code_index["corpus_dir"], CONTEXT_RANKING[:5]
        )

    @pytest.mark.asyncio
    async def test_tenant_without_code_schema_gets_no_context(self, code_index):
        from cogniverse_agents.coding_agent import CodingAgent, CodingDeps

        dispatcher = code_index["dispatcher"]
        assert await dispatcher._code_search(CONTEXT_QUERY, NO_CODE_TENANT) == []

        agent = CodingAgent(
            deps=CodingDeps(tenant_id=NO_CODE_TENANT),
            search_fn=dispatcher._code_search,
            config_manager=_memory_config_manager(),
        )
        assert await agent._search_code_context(CONTEXT_QUERY, NO_CODE_TENANT) == (
            "",
            {},
        )

    @pytest.mark.asyncio
    async def test_code_index_down_fails_the_context_search(
        self, code_index, text_embedder_url
    ):
        """Vespa unreachable for a tenant whose code schema is deployed: the
        code search raises naming the tenant and profile, and the coding
        agent's context search raises it instead of planning without code."""
        from cogniverse_agents.coding_agent import CodingAgent, CodingDeps
        from cogniverse_core.registries.agent_registry import AgentRegistry
        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_foundation.config.unified_config import SystemConfig
        from cogniverse_runtime.agent_dispatcher import (
            AgentDispatcher,
            CodeContextUnavailable,
        )
        from tests.utils.memory_store import (
            InMemoryConfigStore,
            register_deployed_schema,
        )

        store = InMemoryConfigStore()
        store.initialize()
        config_manager = ConfigManager(store=store)
        dead_port = _dead_port()
        config_manager.set_system_config(
            SystemConfig(
                backend_url="http://localhost",
                backend_port=dead_port,
                inference_service_urls={"vllm_omni_embed": text_embedder_url},
            )
        )
        register_deployed_schema(config_manager, CODE_TENANT, CODE_PROFILE)
        dispatcher = AgentDispatcher(
            AgentRegistry(tenant_id=CODE_TENANT, config_manager=config_manager),
            config_manager,
            FilesystemSchemaLoader(Path("configs/schemas")),
        )

        with pytest.raises(CodeContextUnavailable) as raised:
            await dispatcher._code_search(CONTEXT_QUERY, CODE_TENANT)
        cause = raised.value.__cause__
        assert str(raised.value) == (
            f"Code context for tenant {CODE_TENANT} over profile {CODE_PROFILE} "
            f"is unavailable: {type(cause).__name__}: {cause}"
        )
        assert (raised.value.tenant_id, raised.value.profile) == (
            CODE_TENANT,
            CODE_PROFILE,
        )
        assert f"localhost:{dead_port}" in str(cause)

        agent = CodingAgent(
            deps=CodingDeps(tenant_id=CODE_TENANT),
            search_fn=dispatcher._code_search,
            config_manager=_memory_config_manager(),
        )
        with pytest.raises(CodeContextUnavailable) as from_agent:
            await agent._search_code_context(CONTEXT_QUERY, CODE_TENANT)
        assert (from_agent.value.tenant_id, from_agent.value.profile) == (
            CODE_TENANT,
            CODE_PROFILE,
        )


@skip_if_no_lm
class TestCodingAgentWithRealLM:
    """Full integration: configured LM + real Vespa code search + real OpenShell sandbox.

    code_search_infra indexes the code corpus for CODE_TENANT through the code
    ingestion path and connects to this module's OpenShell gateway. The agent
    searches code through the dispatcher's code search, as production builds
    it. Generated code runs in the sandbox.
    """

    @pytest.fixture
    def dspy_configured(self):
        """Configure DSPy with the coding_agent's resolved LLM config."""
        import dspy

        from cogniverse_foundation.config.llm_factory import create_dspy_lm
        from cogniverse_foundation.config.utils import (
            create_default_config_manager,
            get_config,
        )

        cm = create_default_config_manager()
        config = get_config(tenant_id="test:unit", config_manager=cm)
        endpoint = config.get_llm_config().resolve("coding_agent")
        lm = create_dspy_lm(endpoint)
        dspy.configure(lm=lm)
        return lm

    @pytest.mark.asyncio
    async def test_coding_agent_generates_working_code(
        self, dspy_configured, code_search_infra
    ):
        """LLM generates add(2,3) with real code search context, the agent's
        sandbox run and an independent re-run both print exactly 5."""
        from cogniverse_agents.coding_agent import (
            CodingAgent,
            CodingDeps,
            CodingInput,
        )

        infra = code_search_infra
        sandbox = infra["sandbox"]

        deps = CodingDeps(tenant_id=CODE_TENANT, sandbox_manager=sandbox)
        agent = CodingAgent(
            deps=deps,
            search_fn=infra["dispatcher"]._code_search,
            sandbox_manager=sandbox,
            config_manager=_memory_config_manager(),
        )

        input_data = CodingInput(
            task=(
                "Write a Python function called 'add' that takes two numbers "
                "and returns their sum. Print only the result of add(2, 3), "
                "nothing else."
            ),
            language="python",
            max_iterations=3,
            tenant_id=CODE_TENANT,
        )

        result = await agent.process(input_data)

        change = _assert_single_solution(result, input_data.max_iterations)
        assert result.execution_results[-1]["stdout"].strip() == "5"

        generated_code = change["content"]
        verify = await _sandbox_exec_async(
            sandbox, ["python3", "-c", generated_code], timeout_seconds=30
        )
        logger.info(f"Sandbox run: {verify}")
        logger.info(f"Generated code:\n{generated_code}")

        assert verify["exit_code"] == 0, (
            f"Generated code failed in sandbox with exit {verify['exit_code']}.\n"
            f"stderr: {verify['stderr']}\ncode:\n{generated_code}"
        )
        assert verify["stderr"] == ""
        assert verify["stdout"].strip() == "5", (
            f"sandbox run of the generated code printed {verify['stdout']!r}\n"
            f"code:\n{generated_code}"
        )
        assert verify["stderr"] == ""
        assert verify["stdout"].strip() == "5", (
            f"Expected stdout '5' from add(2,3), got: {verify['stdout']!r}\n"
            f"code:\n{generated_code}"
        )

    @pytest.mark.asyncio
    async def test_coding_agent_with_real_code_search(
        self, dspy_configured, code_search_infra
    ):
        """Agent searches the real Vespa code index exactly once with the task
        text, generates email validation, and the validator accepts
        test@example.com inside the OpenShell sandbox."""
        from cogniverse_agents.coding_agent import (
            CodingAgent,
            CodingDeps,
            CodingInput,
        )

        infra = code_search_infra
        sandbox = infra["sandbox"]

        search_calls: list[tuple[str, str]] = []
        search_results: list[list[dict]] = []
        code_search = infra["dispatcher"]._code_search

        async def tracked_search_fn(query: str, tenant_id: str):
            search_calls.append((query, tenant_id))
            hits = await code_search(query, tenant_id)
            search_results.append(hits)
            return hits

        deps = CodingDeps(tenant_id=CODE_TENANT, sandbox_manager=sandbox)
        agent = CodingAgent(
            deps=deps,
            search_fn=tracked_search_fn,
            sandbox_manager=sandbox,
            config_manager=_memory_config_manager(),
        )

        input_data = CodingInput(
            task=(
                "Write a function that validates email addresses using regex "
                "and returns True or False. Print whether 'test@example.com' "
                "is valid."
            ),
            language="python",
            max_iterations=3,
            tenant_id=CODE_TENANT,
        )

        result = await agent.process(input_data)

        assert search_calls == [(input_data.task, CODE_TENANT)]
        (hits,) = search_results
        assert [
            (Path(h["metadata"]["file_path"]).name, h["metadata"]["chunk_name"])
            for h in hits
        ] == EMAIL_TASK_RANKING
        assert [h["document_id"] for h in hits] == [
            infra["document_ids"][chunk] for chunk in EMAIL_TASK_RANKING
        ]
        scores = [h["score"] for h in hits]
        assert scores == sorted(scores, reverse=True)

        change = _assert_single_solution(result, input_data.max_iterations)
        generated_code = change["content"]

        import re as _re

        fn_match = _re.search(r"def\s+(\w+)\s*\(", generated_code)
        assert fn_match, f"no function definition in generated code:\n{generated_code}"
        fn_name = fn_match.group(1)

        test_harness = (
            generated_code + "\n\n"
            f"result = {fn_name}('test@example.com')\n"
            "print('PASS:', bool(result))\n"
        )
        verify = await _sandbox_exec_async(
            sandbox, ["python3", "-c", test_harness], timeout_seconds=30
        )
        logger.info(f"Sandbox run: {verify}")
        logger.info(f"Generated code:\n{generated_code}")

        assert verify["exit_code"] == 0, (
            f"Code + harness failed in sandbox: exit {verify['exit_code']}\n"
            f"stderr: {verify['stderr']}\nharness:\n{test_harness}"
        )
        assert verify["stderr"] == ""
        assert verify["stdout"].strip().splitlines()[-1] == "PASS: True", (
            f"Expected final line 'PASS: True', got: {verify['stdout']!r}\n"
            f"harness:\n{test_harness}"
        )

    @pytest.mark.asyncio
    async def test_coding_agent_writes_and_runs_the_file_the_task_names(
        self, dspy_configured, coding_sandbox
    ):
        """The task names reverse.py: the agent writes exactly that file and
        runs exactly that path, which prints the reversed word."""
        from cogniverse_agents.coding_agent import (
            CodingAgent,
            CodingDeps,
            CodingInput,
        )

        agent = CodingAgent(
            deps=CodingDeps(tenant_id="test", sandbox_manager=coding_sandbox),
            sandbox_manager=coding_sandbox,
            config_manager=_memory_config_manager(),
        )
        input_data = CodingInput(
            task=(
                "Write a Python function that reverses a string, save it as "
                "reverse.py, and run it on 'walkthrough'"
            ),
            language="python",
            max_iterations=3,
            tenant_id="test:unit",
        )

        result = await agent.process(input_data)

        change = _assert_single_solution(result, input_data.max_iterations)
        assert os.path.basename(change["file_path"]) == "reverse.py"
        assert [run["command"] for run in result.execution_results] == [
            f"python {change['file_path']}"
        ] * result.iterations_used
        stdout_lines = result.execution_results[-1]["stdout"].splitlines()
        assert len([line for line in stdout_lines if "hguorhtklaw" in line]) == 1, (
            f"stdout: {stdout_lines!r}\ncode:\n{change['content']}"
        )

    @pytest.mark.asyncio
    async def test_coding_agent_names_the_file_when_the_task_does_not(
        self, dspy_configured, coding_sandbox
    ):
        """With no file named in the task, the model's name passes the file
        name rules and is the file written and run."""
        from cogniverse_agents.coding_agent import (
            CodingAgent,
            CodingDeps,
            CodingInput,
        )

        agent = CodingAgent(
            deps=CodingDeps(tenant_id="test", sandbox_manager=coding_sandbox),
            sandbox_manager=coding_sandbox,
            config_manager=_memory_config_manager(),
        )
        input_data = CodingInput(
            task=(
                "Write a Python function that returns the factorial of a number. "
                "Print only the result of factorial(5), nothing else."
            ),
            language="python",
            max_iterations=3,
            tenant_id="test:unit",
        )

        result = await agent.process(input_data)

        change = _assert_single_solution(result, input_data.max_iterations)
        assert [run["command"] for run in result.execution_results] == [
            f"python {change['file_path']}"
        ] * result.iterations_used
        assert result.execution_results[-1]["stdout"].strip() == "120"
        verify = await _sandbox_exec_async(
            coding_sandbox, ["python3", "-c", change["content"]], timeout_seconds=30
        )
        assert verify == {"stdout": "120\n", "stderr": "", "exit_code": 0}


_WRITE_FILE = "import sys; open(sys.argv[1], 'w').write(sys.argv[2])"

# Real requests, and what each program must do when another program imports it.
WHOLE_PROGRAM_REQUESTS = [
    pytest.param(
        "Write a python script distinct_videos.py that counts distinct videos per "
        "tenant from CSV lines with the columns tenant,video,seconds. Put the "
        "counting in a function count_videos(lines) that takes the lines as "
        "read from a file, header first, and returns a dict. When run, print "
        "the counts for a small built-in sample.",
        "from distinct_videos import count_videos\n"
        "rows = 'tenant,video,seconds\\na,v1,3\\na,v1,4\\na,v2,1\\nb,v1,9\\n'\n"
        "print(sorted(count_videos(rows.splitlines(True)).items()))\n",
        "[('a', 2), ('b', 1)]\n",
        id="distinct-videos",
    ),
    pytest.param(
        "Write a python module lru_ttl.py with a class LruTtlCache(capacity, "
        "ttl_seconds, clock=time.monotonic) with get(key, default=None), "
        "put(key, value) and __len__, evicting the least recently used entry and "
        "dropping entries older than ttl_seconds, also from __len__. When run, "
        "demonstrate each behaviour with asserts.",
        "from lru_ttl import LruTtlCache\n"
        "now = [0]\n"
        "cache = LruTtlCache(2, 10, clock=lambda: now[0])\n"
        "cache.put('a', 1); cache.put('b', 2); cache.get('a'); cache.put('c', 3)\n"
        "print(cache.get('a'), cache.get('b'), cache.get('c'), len(cache))\n"
        "now[0] = 11\n"
        "print(cache.get('a', 'gone'), len(cache))\n",
        "1 None 3 2\ngone 0\n",
        id="lru-cache-with-expiry",
    ),
    pytest.param(
        "Write a single-file python command-line todo app todo.py using only the "
        "standard library: commands add, list, done, remove and search, stored "
        "in a JSON file given by --file, atomic writes, and exit code 2 with a "
        "clear message for an unknown id. It has a class TodoStore(path) with "
        "add(text) returning the int id, done(id), remove(id), search(term) and "
        "items(), the last two returning lists of dicts with id, text and done. "
        "Run without arguments, it runs unittest tests for every command and "
        "exits 0 when they pass.",
        "import os, tempfile\n"
        "from todo import TodoStore\n"
        "path = os.path.join(tempfile.mkdtemp(), 'todo.json')\n"
        "store = TodoStore(path)\n"
        "milk, bob = store.add('buy milk'), store.add('call bob')\n"
        "store.done(milk)\n"
        "kept = TodoStore(path)\n"
        "print([(i['text'], i['done']) for i in kept.items()])\n"
        "print([i['id'] == bob for i in kept.search('bob')])\n"
        "kept.remove(milk)\n"
        "print([i['text'] for i in TodoStore(path).items()])\n",
        "[('buy milk', True), ('call bob', False)]\n[True]\n['call bob']\n",
        id="todo-app",
    ),
]


@skip_if_no_lm
class TestWholeProgramsFromTheServedModel:
    """Served chat model + real OpenShell sandbox: the program delivered for a
    real request is complete, runs, and does what the request names."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("task", "check", "printed"), WHOLE_PROGRAM_REQUESTS)
    async def test_the_delivered_program_runs_and_does_what_was_asked(
        self, ensure_served_llms, coding_sandbox, task, check, printed
    ):
        import dspy

        from cogniverse_agents.coding_agent import CodingAgent, CodingDeps, CodingInput
        from cogniverse_foundation.config.llm_factory import create_dspy_lm
        from cogniverse_foundation.config.unified_config import LLMEndpointConfig
        from cogniverse_foundation.dspy import LenientJSONAdapter
        from tests.fixtures.llm import (
            resolve_api_key,
            resolve_base_url,
            resolve_prefixed_model,
        )

        agent = CodingAgent(
            deps=CodingDeps(tenant_id=_SANDBOX_TENANT),
            sandbox_manager=coding_sandbox,
            config_manager=_memory_config_manager(),
        )
        request = CodingInput(task=task, tenant_id=_SANDBOX_TENANT)
        lm = create_dspy_lm(
            LLMEndpointConfig(
                model=resolve_prefixed_model(),
                api_base=resolve_base_url(),
                api_key=resolve_api_key(),
            )
        )
        with dspy.context(lm=lm, adapter=LenientJSONAdapter()):
            result = await agent.process(request)

        assert (result.success, result.error) == (True, None), result
        change = _assert_single_solution(result, request.max_iterations)
        file_name = os.path.basename(change["file_path"])
        async with coding_sandbox.task_session(
            "coding_agent", _SANDBOX_TENANT
        ) as session:
            for name, source in ((file_name, change["content"]), ("check.py", check)):
                written = await session.exec(
                    ["python3", "-c", _WRITE_FILE, f"/tmp/{name}", source], 30
                )
                assert written["exit_code"] == 0, written
            ran = await session.exec(["python3", "/tmp/check.py"], timeout_seconds=30)
        assert ran == {"stdout": printed, "stderr": "", "exit_code": 0}, change[
            "content"
        ]


HELPER_TENANT = "coding:helpers"
PROMOTION = Path("libs/finetuning/cogniverse_finetuning/evaluation/promotion.py")
THRESHOLDS_TASK = "compute the router's thresholds from holdout predictions"
# The delivered program against the code it was asked to follow, imported from
# the indexed file: the case the model got wrong when it invented the helper,
# tied scores, a target nothing reaches, and 200 random holdouts.
THRESHOLDS_CHECK = """
import dataclasses, importlib.util, random, sys

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.router_thresholds

written, original = load("written", sys.argv[1]), load("original", sys.argv[2])
FIELDS = [f.name for f in dataclasses.fields(original([{"A": 1.0}], ["A"]))]

def read(found):
    get = found.get if isinstance(found, dict) else lambda f: getattr(found, f)
    return [get(f) for f in FIELDS]

def ab(*tops):
    return [{"A": top, "B": round(1 - top, 1)} for top in tops]

cases = {
    "sample": (ab(0.9, 0.8, 0.7, 0.6), list("AABA"), 0.75),
    "tie": (ab(0.9, 0.8, 0.8), list("AAB"), 0.9),
    "never": ([{"A": 0.9, "B": 0.05, "C": 0.05}], ["C"], 0.95),
}
for name, case in cases.items():
    assert read(written(*case)) == read(original(*case)), name
    print(name, read(written(*case))[:2])
rng = random.Random(7)
for _ in range(200):
    size = rng.randint(1, 8)
    rows = [dict(zip("ABC", rng.sample([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 3))) for _ in range(size)]
    case = (rows, rng.choices("ABC", k=size), rng.choice([0.5, 0.75, 0.95]))
    assert read(written(*case)) == read(original(*case)), case
print("random holdouts agree")
"""


@pytest.fixture(scope="module")
def helper_dispatcher(
    code_index, text_embedder_url, vespa_with_schema, tmp_path_factory
):
    """The dispatcher over ``HELPER_TENANT``'s index of this repository's
    promotion module."""
    corpus = tmp_path_factory.mktemp("helper_corpus")
    (corpus / PROMOTION.name).write_text(PROMOTION.read_text())
    _index_code(
        vespa_with_schema,
        text_embedder_url,
        corpus,
        HELPER_TENANT,
        tmp_path_factory.mktemp("helper_out"),
    )
    return code_index["dispatcher"]


@skip_if_no_lm
class TestProgramsFollowTheIndexedHelper:
    """Served chat model + real index + real OpenShell sandbox: a program for
    code that calls a helper behaves as the helper does."""

    @pytest.mark.asyncio
    async def test_router_thresholds_match_the_code_they_were_asked_from(
        self, ensure_served_llms, coding_sandbox, helper_dispatcher
    ):
        import dspy

        from cogniverse_agents.coding_agent import CodingAgent, CodingDeps, CodingInput
        from cogniverse_foundation.config.llm_factory import create_dspy_lm
        from cogniverse_foundation.config.unified_config import LLMEndpointConfig
        from cogniverse_foundation.dspy import LenientJSONAdapter
        from tests.fixtures.llm import (
            resolve_api_key,
            resolve_base_url,
            resolve_prefixed_model,
        )

        agent = CodingAgent(
            deps=CodingDeps(tenant_id=HELPER_TENANT),
            search_fn=helper_dispatcher._code_search,
            definitions_fn=helper_dispatcher._code_definitions,
            sandbox_manager=coding_sandbox,
            config_manager=_memory_config_manager(),
        )
        lm = create_dspy_lm(
            LLMEndpointConfig(
                model=resolve_prefixed_model(),
                api_base=resolve_base_url(),
                api_key=resolve_api_key(),
            )
        )
        with dspy.context(lm=lm, adapter=LenientJSONAdapter()):
            request = CodingInput(task=THRESHOLDS_TASK, tenant_id=HELPER_TENANT)
            result = await agent.process(request)

        assert (result.success, result.error) == (True, None), result
        change = _assert_single_solution(result, request.max_iterations)
        async with coding_sandbox.task_session(
            "coding_agent", HELPER_TENANT
        ) as session:
            for name, source in (
                ("written.py", change["content"]),
                ("original.py", PROMOTION.read_text()),
                ("check.py", THRESHOLDS_CHECK),
            ):
                saved = await session.exec(
                    ["python3", "-c", _WRITE_FILE, f"/tmp/{name}", source], 30
                )
                assert saved["exit_code"] == 0, saved
            ran = await session.exec(
                ["python3", "/tmp/check.py", "/tmp/written.py", "/tmp/original.py"],
                timeout_seconds=30,
            )
        assert ran == {
            "stdout": "sample [0.6, None]\ntie [0.9, 0.2]\nnever [None, None]\n"
            "random holdouts agree\n",
            "stderr": "",
            "exit_code": 0,
        }, change["content"]
