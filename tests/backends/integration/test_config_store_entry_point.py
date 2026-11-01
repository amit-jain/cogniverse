"""The default config manager reaches Vespa through the entry-point group.

cogniverse-vespa registers ``VespaConfigStore`` under ``vespa`` in
``cogniverse.config.stores``; ``create_default_config_manager`` builds it
from the bootstrap config without foundation importing the vespa package.
"""

import importlib.metadata
from uuid import uuid4

import pytest

from cogniverse_foundation.config.store_registry import ConfigStoreRegistry
from cogniverse_foundation.config.utils import create_default_config_manager
from cogniverse_sdk.interfaces.config_store import (
    ConfigScope,
    ConfigStoreUnavailableError,
)
from cogniverse_vespa.config.config_store import VespaConfigStore

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast]

DEAD_PORT = 29071


@pytest.fixture
def fresh_registry():
    ConfigStoreRegistry.reset()
    yield ConfigStoreRegistry
    ConfigStoreRegistry.reset()


def test_vespa_registers_its_config_store_under_vespa():
    assert [
        (entry_point.name, entry_point.value)
        for entry_point in importlib.metadata.entry_points(
            group="cogniverse.config.stores"
        )
    ] == [("vespa", "cogniverse_vespa.config.config_store:VespaConfigStore")]


def test_factory_store_round_trips_a_config_through_vespa(
    shared_vespa, fresh_registry, monkeypatch
):
    monkeypatch.setenv("BACKEND_URL", "http://localhost")
    monkeypatch.setenv("BACKEND_PORT", str(shared_vespa["http_port"]))
    tenant = f"storeep{uuid4().hex[:8]}:tenant"
    value = {"threshold": 0.37, "labels": ["alpha", "beta"]}

    writer = create_default_config_manager().store
    written = writer.set_config(
        tenant_id=tenant,
        scope=ConfigScope.SYSTEM,
        service="entry_point_probe",
        config_key="settings",
        config_value=value,
    )
    reader = create_default_config_manager().store
    read = reader.get_config(
        tenant_id=tenant,
        scope=ConfigScope.SYSTEM,
        service="entry_point_probe",
        config_key="settings",
    )

    assert (type(writer), type(reader)) == (VespaConfigStore, VespaConfigStore)
    assert writer is not reader
    assert reader.source == (
        "vespa",
        f"http://localhost:{shared_vespa['http_port']}",
        "config_metadata",
    )
    assert (read.tenant_id, read.service, read.config_key, read.version) == (
        tenant,
        "entry_point_probe",
        "settings",
        written.version,
    )
    assert read.config_value == value


def test_unknown_store_name_raises_naming_vespa(fresh_registry, tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "config.json").write_text(
        '{"backend": {"type": "elasticsearch"}}'
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError) as raised:
        create_default_config_manager()

    assert str(raised.value) == (
        "Config Store 'elasticsearch' not found. Available: ['vespa']"
    )


def test_factory_store_read_against_a_dead_backend_raises(fresh_registry, monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "http://localhost")
    monkeypatch.setenv("BACKEND_PORT", str(DEAD_PORT))

    store = create_default_config_manager().store

    with pytest.raises(ConfigStoreUnavailableError):
        store.get_config(
            tenant_id="storeep:dead",
            scope=ConfigScope.SYSTEM,
            service="entry_point_probe",
            config_key="settings",
        )
    assert store.source == (
        "vespa",
        f"http://localhost:{DEAD_PORT}",
        "config_metadata",
    )
