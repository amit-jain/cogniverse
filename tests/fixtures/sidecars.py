"""Sidecar fixtures and the session's sidecar report, shared by every subsuite.

``tests/conftest.py`` registers this plugin through ``pytest_plugins``.
``tests/ingestion/pytest.ini`` makes ``tests/ingestion`` the rootdir, which
leaves ``tests/conftest.py`` out of such a session, so
``tests/ingestion/conftest.py`` registers it from ``pytest_configure``.
Either way it is registered once and its hooks run once per session:

- ``pytest_sessionstart`` removes containers whose owning pytest process died
  without teardown, before collection, so a session that never provisions a
  sidecar still clears what a killed session left holding host RAM.
- ``pytest_terminal_summary`` prints that reap and every model endpoint
  decision the session made (``tests/utils/model_resolution.py``), whatever
  the capture mode and whether tests passed.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from cogniverse_foundation.config.text_embedding import (
    DEFAULT_TEXT_EMBEDDING_MODEL,
    TextEmbedder,
    embedding_service_spec,
)

_REAP_REPORT = pytest.StashKey[str | None]()


def reap_at_session_start() -> str | None:
    """Reap dead-owner containers and return the summary line, if there is one.

    Without a docker CLI no test container can exist, so there is nothing to
    reap. A docker that cannot list or remove is reported, not raised: the
    session's own tests decide whether they need docker.
    """
    from tests.utils.vllm_sidecar import reap_dead_owner_containers

    try:
        removed = reap_dead_owner_containers()
    except FileNotFoundError:
        return None
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        return f"dead-owner container reap failed: {exc}"
    if not removed:
        return None
    return "reaped dead-owner containers: " + ", ".join(removed)


def pytest_sessionstart(session: pytest.Session) -> None:
    session.config.stash[_REAP_REPORT] = reap_at_session_start()


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    lines = []
    reap = config.stash.get(_REAP_REPORT, None)
    if reap is not None:
        lines.append(reap)
    # A process that never imported the resolvers made no model decision.
    resolutions = sys.modules.get("tests.utils.model_resolution")
    if resolutions is not None:
        for resolution, calls in resolutions.resolution_counts():
            line = resolution.summary_line()
            lines.append(line if calls == 1 else f"{line} x{calls}")
    if not lines:
        return
    terminalreporter.section("test sidecars")
    for line in lines:
        terminalreporter.write_line(line)


@pytest.fixture(scope="session")
def pylate_server(remote_inference):
    """LateOn served by the cluster's PyLate service (deploy/pylate) exposing
    the production ``/pooling`` contract.

    The service owns PyLate's exact encode for both directions: query
    expansion over masked padding positions and the document punctuation
    skiplist. Generic vLLM ``/pooling`` cannot reproduce the query side
    because its request schema carries no attention mask.
    """
    return remote_inference.resolve("colbert_pylate").base_url


@pytest.fixture(scope="module")
def served_code_colbert(remote_inference):
    """The pinned code encoder served by the cluster's PyLate service."""
    from cogniverse_core.common.models.model_loaders import RemoteColBERTLoader

    endpoint = remote_inference.resolve("code_colbert_pylate")
    loader = RemoteColBERTLoader(
        model_name=endpoint.model_id,
        config={"remote_inference_url": endpoint.base_url},
        _resolved_headers=dict(endpoint.headers),
    )
    model, _ = loader.load_model()
    try:
        yield model
    finally:
        model._close()


def inject_gliner_url(config_manager, url: str) -> None:
    """Register the GLiNER service URL the runtime's dispatcher and
    orchestrator read from ``SystemConfig.inference_service_urls``, beside the
    endpoints already configured."""
    sys_cfg = config_manager.get_system_config()
    sys_cfg.inference_service_urls = dict(sys_cfg.inference_service_urls)
    sys_cfg.inference_service_urls["gliner"] = url
    config_manager.set_system_config(sys_cfg)


@pytest.fixture(scope="session")
def gliner_url(remote_inference):
    """Base URL of the cluster's GLiNER service, the production entity and
    routing classifier."""
    return remote_inference.resolve("gliner").base_url


@pytest.fixture(scope="session")
def served_text_embedder(remote_inference) -> TextEmbedder:
    """The model that embeds a deployment's text and the cluster endpoint that
    serves it, as ``text_embedder`` resolves them from a SystemConfig."""
    endpoint = remote_inference.resolve(
        embedding_service_spec(DEFAULT_TEXT_EMBEDDING_MODEL).name
    )
    return TextEmbedder(
        model=endpoint.model_id,
        service=embedding_service_spec(DEFAULT_TEXT_EMBEDDING_MODEL).name,
        url=endpoint.base_url,
    )


@pytest.fixture(scope="module")
def served_semantic_embedder(remote_inference):
    """Point the shared semantic embedder at the cluster's text model, the way the
    runtime entrypoint configures it, and restore the prior defaults after."""
    from cogniverse_core.common.models import semantic_embedder as module

    endpoint = remote_inference.resolve(
        embedding_service_spec(DEFAULT_TEXT_EMBEDDING_MODEL).name
    )
    original = (module._CONFIGURED_REMOTE_URL, module._CONFIGURED_MODEL_NAME)
    module.configure_semantic_embedder_defaults(
        remote_url=endpoint.base_url, model_name=endpoint.model_id
    )
    try:
        yield endpoint
    finally:
        module.configure_semantic_embedder_defaults(
            remote_url=original[0], model_name=original[1]
        )
        module.reset_semantic_embedder_cache()
