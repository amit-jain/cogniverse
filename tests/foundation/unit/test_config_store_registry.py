"""create_default_config_manager builds the store its config names, found
through the ``cogniverse.config.stores`` entry-point group.

The workspace installs cogniverse-vespa, so ``vespa`` is always discovered
beside the store a test registers by hand.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from cogniverse_foundation.config.store_registry import ConfigStoreRegistry
from cogniverse_foundation.config.utils import create_default_config_manager
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


class AddressedMemoryStore(InMemoryConfigStore):
    """An in-memory store that records the endpoint it was built for."""

    def __init__(self, backend_url: str, backend_port: int):
        super().__init__()
        self.endpoint = (backend_url, backend_port)


@pytest.fixture
def registry():
    ConfigStoreRegistry.reset()
    yield ConfigStoreRegistry
    ConfigStoreRegistry.reset()


@pytest.fixture
def bootstrap(tmp_path, monkeypatch):
    """Point the factory's bootstrap at ``tmp_path/configs/config.json``."""

    def write(store_type: str):
        (tmp_path / "configs").mkdir(exist_ok=True)
        (tmp_path / "configs" / "config.json").write_text(
            json.dumps({"backend": {"type": store_type}})
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BACKEND_URL", "http://store.invalid")
    monkeypatch.setenv("BACKEND_PORT", "41090")
    return write


def test_factory_builds_the_store_registered_under_the_configured_name(
    registry, bootstrap
):
    registry.register("addressed_memory", AddressedMemoryStore)
    bootstrap("addressed_memory")

    first = create_default_config_manager()
    second = create_default_config_manager()

    assert type(first.store) is AddressedMemoryStore
    assert first.store.endpoint == ("http://store.invalid", 41090)
    assert first.store is not second.store


def test_unknown_store_name_raises_naming_the_available_stores(registry, bootstrap):
    registry.register("addressed_memory", AddressedMemoryStore)
    bootstrap("nosuch")

    with pytest.raises(ValueError) as raised:
        create_default_config_manager()

    assert str(raised.value) == (
        "Config Store 'nosuch' not found. Available: ['addressed_memory', 'vespa']"
    )


def test_concurrent_cold_builds_each_get_their_own_store(registry, bootstrap):
    registry.register("addressed_memory", AddressedMemoryStore)
    bootstrap("addressed_memory")
    callers = 8
    barrier = threading.Barrier(callers)

    def build(_):
        barrier.wait(timeout=5)
        return create_default_config_manager().store

    with ThreadPoolExecutor(max_workers=callers) as pool:
        stores = list(pool.map(build, range(callers)))

    assert [type(store) for store in stores] == [AddressedMemoryStore] * callers
    assert len({id(store) for store in stores}) == callers
    assert registry.list_available() == ["addressed_memory", "vespa"]
