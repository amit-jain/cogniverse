"""
Integration tests for Adapter Registry with real Vespa Docker instance.

Tests actual adapter registration, querying, activation, and lifecycle
operations against the project-wide ``shared_vespa`` container.
adapter_registry schema is one of the metadata schemas deployed at
``shared_vespa`` session start, so this fixture just forwards the
connection info.

Requires Docker to be running.
"""

import logging

import pytest

# shared_vespa resolves via this package's conftest re-export; a module-level
# import here would define a second FixtureDef with its own session cache and
# boot a duplicate Vespa container mid-sweep.

logger = logging.getLogger(__name__)


@pytest.fixture(scope="module")
def vespa_instance(shared_vespa):  # noqa: F811
    """Compatibility shim: yields shared_vespa's connection info.
    adapter_registry schema is already deployed at session start.
    """
    yield {
        "http_port": shared_vespa["http_port"],
        "config_port": shared_vespa["config_port"],
        "base_url": shared_vespa["base_url"],
        "container_name": shared_vespa["container_name"],
    }


@pytest.fixture
def adapter_store(vespa_instance):
    """Create VespaAdapterStore connected to test Vespa instance."""
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    http_port = vespa_instance["http_port"]
    logger.info(f"Creating VespaAdapterStore with http_port={http_port}")

    store = VespaAdapterStore(
        backend_url="http://localhost",
        backend_port=http_port,
    )
    return store


@pytest.fixture
def adapter_registry(adapter_store):
    """Create AdapterRegistry with real Vespa store."""
    from cogniverse_core.adapters import AdapterRegistry

    return AdapterRegistry(store=adapter_store)


@pytest.mark.integration
@pytest.mark.ci_fast
class TestAdapterRegistryVespaIntegration:
    """Integration tests for AdapterRegistry with real Vespa."""

    def test_health_check(self, adapter_store):
        """Test that Vespa adapter store is healthy."""
        assert adapter_store.health_check() is True

    def test_register_and_get_adapter(self, adapter_registry):
        """Test registering and retrieving an adapter."""
        # Register adapter
        adapter_id = adapter_registry.register_adapter(
            tenant_id="test_tenant",
            name="routing_sft_integration",
            version="1.0.0",
            base_model="HuggingFaceTB/SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/test_adapter",
            agent_type="routing",
            metrics={"train_loss": 0.45, "epochs": 3},
            training_config={"batch_size": 4, "learning_rate": 2e-4},
        )

        assert adapter_id is not None
        logger.info(f"Registered adapter: {adapter_id}")

        # Retrieve adapter
        adapter = adapter_registry.get_adapter(adapter_id)

        assert adapter is not None
        assert adapter.adapter_id == adapter_id
        assert adapter.tenant_id == "test_tenant"
        assert adapter.name == "routing_sft_integration"
        assert adapter.version == "1.0.0"
        assert adapter.base_model == "HuggingFaceTB/SmolLM-135M"
        assert adapter.model_type == "llm"
        assert adapter.training_method == "sft"
        assert adapter.agent_type == "routing"
        assert adapter.metrics["train_loss"] == 0.45
        assert adapter.status == "inactive"
        assert adapter.is_active is False

    def test_register_adapter_with_uri(self, adapter_registry):
        """Test registering an adapter with cloud storage URI."""
        adapter_id = adapter_registry.register_adapter(
            tenant_id="test_tenant",
            name="routing_sft_hf",
            version="1.0.0",
            base_model="HuggingFaceTB/SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/local_adapter",
            adapter_uri="hf://myorg/routing-adapter/v1",
            agent_type="routing",
        )

        adapter = adapter_registry.get_adapter(adapter_id)

        assert adapter is not None
        assert adapter.adapter_uri == "hf://myorg/routing-adapter/v1"
        assert adapter.get_effective_uri() == "hf://myorg/routing-adapter/v1"

    def test_list_adapters_by_tenant(self, adapter_registry):
        """Test listing adapters filtered by tenant."""
        # Register adapters for different tenants
        adapter_registry.register_adapter(
            tenant_id="tenant_a",
            name="adapter_1",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/adapter_1",
            agent_type="routing",
        )

        adapter_registry.register_adapter(
            tenant_id="tenant_a",
            name="adapter_2",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="dpo",
            adapter_path="/tmp/adapter_2",
            agent_type="routing",
        )

        adapter_registry.register_adapter(
            tenant_id="tenant_b",
            name="adapter_3",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/adapter_3",
            agent_type="routing",
        )

        # List adapters for tenant_a
        adapters_a = adapter_registry.list_adapters(tenant_id="tenant_a")
        assert len(adapters_a) >= 2
        assert all(a.tenant_id == "tenant_a" for a in adapters_a)

        # List adapters for tenant_b
        adapters_b = adapter_registry.list_adapters(tenant_id="tenant_b")
        assert len(adapters_b) >= 1
        assert all(a.tenant_id == "tenant_b" for a in adapters_b)

    def test_list_adapters_by_agent_type(self, adapter_registry):
        """Test listing adapters filtered by agent type."""
        # Register adapters for different agent types
        adapter_registry.register_adapter(
            tenant_id="tenant_filter",
            name="routing_adapter",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/routing",
            agent_type="routing",
        )

        adapter_registry.register_adapter(
            tenant_id="tenant_filter",
            name="profile_adapter",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/profile",
            agent_type="profile_selection",
        )

        # List only routing adapters
        routing_adapters = adapter_registry.list_adapters(
            tenant_id="tenant_filter", agent_type="routing"
        )
        assert len(routing_adapters) >= 1
        assert all(a.agent_type == "routing" for a in routing_adapters)

    def test_activate_and_get_active_adapter(self, adapter_registry):
        """Test activating an adapter and retrieving active adapter."""
        # Register two adapters
        adapter_id_1 = adapter_registry.register_adapter(
            tenant_id="tenant_active",
            name="routing_v1",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/v1",
            agent_type="routing",
        )

        adapter_id_2 = adapter_registry.register_adapter(
            tenant_id="tenant_active",
            name="routing_v2",
            version="2.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/v2",
            agent_type="routing",
        )

        # Initially no active adapter
        active = adapter_registry.get_active_adapter("tenant_active", "routing")
        # May be None or previous test's adapter

        # Activate first adapter
        adapter_registry.activate_adapter(adapter_id_1)

        active = adapter_registry.get_active_adapter("tenant_active", "routing")
        assert active is not None
        assert active.adapter_id == adapter_id_1
        assert active.is_active is True

        # Activate second adapter (should deactivate first)
        adapter_registry.activate_adapter(adapter_id_2)

        active = adapter_registry.get_active_adapter("tenant_active", "routing")
        assert active is not None
        assert active.adapter_id == adapter_id_2
        assert active.is_active is True

        # First adapter should be deactivated
        adapter_1 = adapter_registry.get_adapter(adapter_id_1)
        assert adapter_1.is_active is False

    def test_deactivate_adapter(self, adapter_registry):
        """Test deactivating an adapter."""
        adapter_id = adapter_registry.register_adapter(
            tenant_id="tenant_deactivate",
            name="to_deactivate",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/deactivate",
            agent_type="routing",
        )

        # Activate
        adapter_registry.activate_adapter(adapter_id)
        adapter = adapter_registry.get_adapter(adapter_id)
        assert adapter.is_active is True

        # Deactivate
        adapter_registry.deactivate_adapter(adapter_id)
        adapter = adapter_registry.get_adapter(adapter_id)
        assert adapter.is_active is False

    def test_deprecate_adapter(self, adapter_registry):
        """Test deprecating an adapter."""
        adapter_id = adapter_registry.register_adapter(
            tenant_id="tenant_deprecate",
            name="to_deprecate",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/deprecate",
            agent_type="routing",
        )

        # Activate first
        adapter_registry.activate_adapter(adapter_id)

        # Deprecate
        adapter_registry.deprecate_adapter(adapter_id)

        adapter = adapter_registry.get_adapter(adapter_id)
        assert adapter.status == "deprecated"
        assert adapter.is_active is False

    def test_delete_adapter(self, adapter_registry):
        """Test deleting an adapter from registry."""
        adapter_id = adapter_registry.register_adapter(
            tenant_id="tenant_delete",
            name="to_delete",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/delete",
            agent_type="routing",
        )

        # Verify it exists
        adapter = adapter_registry.get_adapter(adapter_id)
        assert adapter is not None

        # Delete
        result = adapter_registry.delete_adapter(adapter_id)
        assert result is True

        # Verify it's gone
        adapter = adapter_registry.get_adapter(adapter_id)
        assert adapter is None

    def test_get_latest_version(self, adapter_registry):
        """Test getting latest version of an adapter by name."""
        # Register multiple versions
        adapter_registry.register_adapter(
            tenant_id="tenant_version",
            name="versioned_adapter",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/v1.0.0",
            agent_type="routing",
        )

        adapter_registry.register_adapter(
            tenant_id="tenant_version",
            name="versioned_adapter",
            version="2.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/v2.0.0",
            agent_type="routing",
        )

        adapter_registry.register_adapter(
            tenant_id="tenant_version",
            name="versioned_adapter",
            version="1.5.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/v1.5.0",
            agent_type="routing",
        )

        # Get latest version
        latest = adapter_registry.get_latest_version(
            tenant_id="tenant_version", name="versioned_adapter"
        )

        assert latest is not None
        assert latest.version == "2.0.0"


@pytest.mark.integration
@pytest.mark.ci_fast
class TestAdapterStoreUnfilledHits:
    def test_stats_count_the_adapters_a_new_tenant_registers(
        self, adapter_store, adapter_registry
    ):
        import uuid

        tenant = f"stats_{uuid.uuid4().hex[:8]}"
        before = adapter_store.get_stats()
        ids = [
            adapter_registry.register_adapter(
                tenant_id=tenant,
                name=f"stats_{n}",
                version="1.0.0",
                base_model="SmolLM-135M",
                model_type="llm",
                training_method="sft",
                adapter_path=f"/tmp/stats_{n}",
                agent_type="routing",
            )
            for n in range(2)
        ]
        try:
            adapter_registry.activate_adapter(ids[0])

            after = adapter_store.get_stats()

            statuses = set(before["adapters_by_status"]) | set(
                after["adapters_by_status"]
            )
            assert (
                after["total_adapters"] - before["total_adapters"],
                after["total_tenants"] - before["total_tenants"],
                {
                    status: after["adapters_by_status"].get(status, 0)
                    - before["adapters_by_status"].get(status, 0)
                    for status in statuses
                    if after["adapters_by_status"].get(status, 0)
                    != before["adapters_by_status"].get(status, 0)
                },
            ) == (2, 1, {"active": 1, "inactive": 1})
        finally:
            for adapter_id in ids:
                adapter_store.delete_adapter(adapter_id)

    def test_stats_over_a_hit_without_its_tenant_raise_degraded(self, adapter_store):
        """An adapter row whose summary carries none of the stats fields comes
        back from Vespa as a hit without fields and without ``root.errors``,
        the shape a row deleted between match and summary fill takes."""
        import uuid

        from cogniverse_vespa._vespa_factory import VespaQueryDegraded

        hole = f"hole_{uuid.uuid4().hex[:8]}"
        adapter_store.vespa_app.feed_data_point(
            schema="adapter_registry", data_id=hole, fields={"agent_type": hole}
        )
        try:
            hits = adapter_store.vespa_app.query(
                yql=(
                    "select adapter_id, tenant_id, status from adapter_registry "
                    f'where agent_type contains "{hole}"'
                )
            ).get_json()["root"]["children"]
            assert [sorted(hit) for hit in hits] == [["id", "relevance", "source"]]

            with pytest.raises(VespaQueryDegraded) as raised:
                adapter_store.get_stats()

            assert str(raised.value) == (
                f"Vespa returned hit {hits[0]['id']} for adapter stats "
                "without summary fields ['tenant_id']"
            )
        finally:
            adapter_store.vespa_app.delete_data(schema="adapter_registry", data_id=hole)


@pytest.mark.integration
@pytest.mark.ci_fast
class TestInferenceIntegration:
    """Integration tests for inference helper functions."""

    def test_get_active_adapter_for_inference(self, adapter_registry):
        """Test inference helper to get active adapter."""

        # Register and activate an adapter
        adapter_id = adapter_registry.register_adapter(
            tenant_id="inference_tenant",
            name="inference_adapter",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/inference_adapter",
            adapter_uri="hf://myorg/inference-adapter",
            agent_type="routing",
        )

        adapter_registry.activate_adapter(adapter_id)

        # Use inference helper (note: this creates its own registry instance)
        # For integration test, we verify the adapter was activated via direct query
        active = adapter_registry.get_active_adapter("inference_tenant", "routing")

        assert active is not None
        assert active.name == "inference_adapter"
        assert active.get_effective_uri() == "hf://myorg/inference-adapter"

    def test_list_available_adapters_for_inference(self, adapter_registry):
        """Test listing adapters for inference."""
        # Register adapters
        adapter_registry.register_adapter(
            tenant_id="list_inference_tenant",
            name="adapter_a",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/a",
            agent_type="routing",
        )

        adapter_id = adapter_registry.register_adapter(
            tenant_id="list_inference_tenant",
            name="adapter_b",
            version="1.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path="/tmp/b",
            agent_type="routing",
        )

        # Activate one
        adapter_registry.activate_adapter(adapter_id)

        # List active adapters
        active_adapters = adapter_registry.list_adapters(
            tenant_id="list_inference_tenant", status="active"
        )

        assert len(active_adapters) >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "--log-cli-level=INFO"])


@pytest.mark.integration
@pytest.mark.ci_fast
class TestClassifierAdapters:
    def test_a_classifier_adapter_round_trips_and_activates_alone(
        self, adapter_registry
    ):
        import uuid

        tenant = f"acme:router-{uuid.uuid4().hex[:8]}"
        metrics = {"holdout_accuracy": 0.933, "per_class": {"video": "83/89"}}
        training_config = {"rank": 16, "alpha": 32, "targets": ["query_proj", "dense"]}

        def register(name, model_type, method, agent_type):
            return adapter_registry.register_adapter(
                tenant_id=tenant,
                name=name,
                version="1.0.0",
                base_model="knowledgator/gliclass-v4-edge",
                model_type=model_type,
                training_method=method,
                adapter_path=f"/adapters/{name}",
                agent_type=agent_type,
                metrics=metrics,
                training_config=training_config,
            )

        first = register("router_a", "classifier", "classifier_lora", "gateway_router")
        second = register("router_b", "classifier", "classifier_lora", "gateway_router")
        llm = register("routing_sft", "llm", "sft", "routing")

        adapter_registry.activate_adapter(second)

        active = adapter_registry.get_active_adapter(tenant, "gateway_router")
        assert (
            active.adapter_id,
            active.model_type,
            active.training_method,
            active.base_model,
            active.metrics,
            active.training_config,
        ) == (
            second,
            "classifier",
            "classifier_lora",
            "knowledgator/gliclass-v4-edge",
            metrics,
            training_config,
        )
        assert adapter_registry.get_adapter(first).status == "inactive"
        assert adapter_registry.get_adapter(llm).status == "inactive"
        assert adapter_registry.get_active_adapter(tenant, "routing") is None


class _ActiveSetProxy:
    """The real Vespa ops, with two seams: every caller that reads a tenant's
    active adapters waits after that read until all racers have read, and a
    write of one named adapter can be made to fail."""

    def __init__(self, ops, barrier=None, fail_write_of=None):
        self._ops = ops
        self._barrier = barrier
        self.fail_write_of = fail_write_of
        self.active_set_reads = 0

    def query(self, yql, **kwargs):
        response = self._ops.query(yql=yql, **kwargs)
        if "is_active = 1" in yql:
            self.active_set_reads += 1
            if self._barrier is not None:
                self._barrier.wait()
        return response

    def feed_data_point(self, schema, data_id, fields, **kwargs):
        if fields["adapter_id"] == self.fail_write_of:
            raise ConnectionError(f"write of {self.fail_write_of} refused")
        return self._ops.feed_data_point(
            schema=schema, data_id=data_id, fields=fields, **kwargs
        )

    def __getattr__(self, name):
        return getattr(self._ops, name)


def _proxied_registry(vespa_instance, **proxy_kwargs):
    from cogniverse_core.adapters import AdapterRegistry
    from cogniverse_vespa._vespa_factory import make_persistent_vespa_ops
    from cogniverse_vespa.registry.adapter_store import VespaAdapterStore

    proxy = _ActiveSetProxy(
        make_persistent_vespa_ops(
            url="http://localhost", port=vespa_instance["http_port"]
        ),
        **proxy_kwargs,
    )
    return AdapterRegistry(store=VespaAdapterStore(vespa_app=proxy)), proxy


def _register_routing_adapters(adapter_registry, tenant, count):
    return [
        adapter_registry.register_adapter(
            tenant_id=tenant,
            name=f"routing_v{i}",
            version=f"{i}.0.0",
            base_model="SmolLM-135M",
            model_type="llm",
            training_method="sft",
            adapter_path=f"/tmp/routing_v{i}",
            agent_type="routing",
        )
        for i in range(count)
    ]


@pytest.mark.integration
class TestConcurrentActivation:
    def test_racing_activations_leave_only_the_newest_active(
        self, adapter_registry, adapter_store, vespa_instance
    ):
        import threading
        import uuid

        tenant = f"acme:race-{uuid.uuid4().hex[:8]}"
        ids = _register_routing_adapters(adapter_registry, tenant, 6)
        adapter_registry.activate_adapter(ids[0])
        racers = ids[1:]
        barrier = threading.Barrier(len(racers), timeout=60)
        proxies, errors = [], []

        def activate(adapter_id):
            registry, proxy = _proxied_registry(vespa_instance, barrier=barrier)
            proxies.append(proxy)
            try:
                registry.activate_adapter(adapter_id)
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=activate, args=(a,)) for a in racers]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []
        assert [p.active_set_reads for p in proxies] == [1] * len(racers)
        docs = {a: adapter_store.get_adapter(a)["fields"] for a in ids}
        assert sorted(docs[a]["status"] for a in ids) == ["active"] + ["inactive"] * 5
        newest = max(racers, key=lambda a: (docs[a]["activated_at_ns"], a))
        assert {a: docs[a]["status"] for a in ids} == {
            a: "active" if a == newest else "inactive" for a in ids
        }
        assert {a: docs[a]["is_active"] for a in ids} == {
            a: int(a == newest) for a in ids
        }
        assert adapter_registry.get_active_adapter(tenant, "routing").adapter_id == (
            newest
        )

    def test_a_refused_activation_write_keeps_the_previous_adapter_serving(
        self, adapter_registry, vespa_instance
    ):
        import uuid

        tenant = f"acme:refused-{uuid.uuid4().hex[:8]}"
        current, target = _register_routing_adapters(adapter_registry, tenant, 2)
        adapter_registry.activate_adapter(current)
        registry, _ = _proxied_registry(vespa_instance, fail_write_of=target)

        with pytest.raises(ConnectionError) as raised:
            registry.activate_adapter(target)

        assert str(raised.value) == f"write of {target} refused"
        assert adapter_registry.get_active_adapter(tenant, "routing").adapter_id == (
            current
        )
        assert (
            adapter_registry.get_adapter(current).status,
            adapter_registry.get_adapter(target).status,
        ) == ("active", "inactive")

    def test_a_refused_deactivation_raises_and_the_new_adapter_serves(
        self, adapter_registry, vespa_instance
    ):
        import uuid

        tenant = f"acme:stale-{uuid.uuid4().hex[:8]}"
        current, target = _register_routing_adapters(adapter_registry, tenant, 2)
        adapter_registry.activate_adapter(current)
        registry, proxy = _proxied_registry(vespa_instance, fail_write_of=current)

        with pytest.raises(RuntimeError) as raised:
            registry.activate_adapter(target)

        assert str(raised.value) == (
            f"Activated {target} for {tenant}/routing but could not deactivate "
            f"{current}"
        )
        assert str(raised.value.__cause__) == f"write of {current} refused"
        assert adapter_registry.get_active_adapter(tenant, "routing").adapter_id == (
            target
        )

        proxy.fail_write_of = None
        registry.activate_adapter(target)

        assert (
            adapter_registry.get_adapter(current).status,
            adapter_registry.get_adapter(target).status,
        ) == ("inactive", "active")
