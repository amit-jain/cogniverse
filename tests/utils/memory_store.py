"""
In-memory ConfigStore and AdapterStore implementations for unit testing.

Provides a simple dict-based storage that doesn't require
any external backend (Vespa, SQLite, etc.).
"""

from datetime import datetime, timezone
from threading import RLock
from typing import Any, Dict, List, Optional

from cogniverse_sdk.interfaces.adapter_store import AdapterStore
from cogniverse_sdk.interfaces.config_store import (
    ConfigEntry,
    ConfigScope,
    ImmutableConfigStore,
)


class InMemoryConfigStore(ImmutableConfigStore):
    """
    In-memory ConfigStore implementation for unit tests.

    Stores all configurations in memory using dictionaries.
    No persistence - data is lost when the instance is destroyed.
    """

    def __init__(self):
        # Storage: {config_id: {version: ConfigEntry}}
        self._storage: Dict[str, Dict[int, ConfigEntry]] = {}
        self._initialized = False
        self._lock = RLock()
        self._immutable: Dict[tuple, ConfigEntry] = {}
        self._immutable_order: List[tuple] = []

    @property
    def source(self) -> tuple[str, int]:
        """This instance: two in-memory stores never share entries."""
        return ("memory", id(self))

    def put_immutable_config(
        self,
        tenant_id: str,
        scope: ConfigScope,
        service: str,
        config_key: str,
        config_value: Dict[str, Any],
    ) -> ConfigEntry:
        """Write version one once; an identical value is idempotent."""
        with self._lock:
            existing = self._immutable.get((tenant_id, scope, service, config_key))
            if existing is not None:
                if existing.config_value != config_value:
                    raise ValueError(
                        f"Immutable config {config_key} already holds a different value"
                    )
                return existing
            now = datetime.now(timezone.utc)
            entry = ConfigEntry(
                tenant_id=tenant_id,
                scope=scope,
                service=service,
                config_key=config_key,
                config_value=dict(config_value),
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._immutable[(tenant_id, scope, service, config_key)] = entry
            self._immutable_order.append((tenant_id, scope, service, config_key))
            return entry

    def get_immutable_config(
        self,
        tenant_id: str,
        scope: ConfigScope,
        service: str,
        config_key: str,
    ) -> Optional[ConfigEntry]:
        with self._lock:
            return self._immutable.get((tenant_id, scope, service, config_key))

    def list_immutable_configs(
        self,
        tenant_id: str,
        scope: ConfigScope,
        service: str,
        *,
        page_size: int = 100,
        continuation: Optional[str] = None,
    ) -> tuple[List[ConfigEntry], Optional[str]]:
        """One bounded page in insertion order; the cursor is the offset."""
        with self._lock:
            matching = [
                self._immutable[key]
                for key in self._immutable_order
                if key[0] == tenant_id and key[1] == scope and key[2] == service
            ]
        start = int(continuation) if continuation is not None else 0
        page = matching[start : start + page_size]
        next_offset = start + len(page)
        return page, (str(next_offset) if next_offset < len(matching) else None)

    def initialize(self) -> None:
        """Initialize the in-memory store."""
        self._initialized = True

    def set_config(
        self,
        tenant_id: str,
        scope: ConfigScope,
        service: str,
        config_key: str,
        config_value: Dict[str, Any],
    ) -> ConfigEntry:
        """Store or update a configuration entry."""
        with self._lock:
            config_id = f"{tenant_id}:{scope.value}:{service}:{config_key}"
            now = datetime.now(timezone.utc)

            if config_id in self._storage:
                versions = self._storage[config_id]
                next_version = max(versions.keys()) + 1
                created_at = min(v.created_at for v in versions.values())
            else:
                self._storage[config_id] = {}
                next_version = 1
                created_at = now

            entry = ConfigEntry(
                tenant_id=tenant_id,
                scope=scope,
                service=service,
                config_key=config_key,
                config_value=config_value,
                version=next_version,
                created_at=created_at,
                updated_at=now,
            )

            self._storage[config_id][next_version] = entry
            return entry

    def compare_and_set_config(
        self,
        tenant_id: str,
        scope: ConfigScope,
        service: str,
        config_key: str,
        config_value: Dict[str, Any],
        *,
        expected_version: int,
    ) -> Optional[ConfigEntry]:
        """Append one revision while excluding competing writers."""
        if expected_version < 0:
            raise ValueError("expected_version must be nonnegative")
        with self._lock:
            current = self.get_config(tenant_id, scope, service, config_key)
            actual_version = 0 if current is None else current.version
            if actual_version != expected_version:
                return None
            return self.set_config(tenant_id, scope, service, config_key, config_value)

    def get_config(
        self,
        tenant_id: str,
        scope: ConfigScope,
        service: str,
        config_key: str,
        version: Optional[int] = None,
    ) -> Optional[ConfigEntry]:
        """Retrieve a configuration entry."""
        config_id = f"{tenant_id}:{scope.value}:{service}:{config_key}"

        if config_id not in self._storage:
            return None

        versions = self._storage[config_id]
        if not versions:
            return None

        if version is not None:
            # VespaConfigStore coerces int(version); mirror it so a string
            # version behaves identically against both stores.
            return versions.get(int(version))
        else:
            # Return latest version
            latest_version = max(versions.keys())
            return versions[latest_version]

    def get_config_history(
        self,
        tenant_id: str,
        scope: ConfigScope,
        service: str,
        config_key: str,
        limit: int = 10,
    ) -> List[ConfigEntry]:
        """Get configuration history (all versions)."""
        config_id = f"{tenant_id}:{scope.value}:{service}:{config_key}"

        if config_id not in self._storage:
            return []

        versions = self._storage[config_id]
        sorted_entries = sorted(
            versions.values(),
            key=lambda e: e.version,
            reverse=True,
        )
        return sorted_entries[:limit]

    def list_configs(
        self,
        tenant_id: str,
        scope: Optional[ConfigScope] = None,
        service: Optional[str] = None,
    ) -> List[ConfigEntry]:
        """List all configurations matching criteria."""
        results = []

        for config_id, versions in self._storage.items():
            if not versions:
                continue

            latest_version = max(versions.keys())
            entry = versions[latest_version]

            # Filter by tenant
            if entry.tenant_id != tenant_id:
                continue

            # Filter by scope
            if scope is not None and entry.scope != scope:
                continue

            # Filter by service
            if service is not None and entry.service != service:
                continue

            results.append(entry)

        return results

    def list_all_configs(
        self,
        scope: Optional[ConfigScope] = None,
        service: Optional[str] = None,
        config_key_suffix: Optional[str] = None,
    ) -> List[ConfigEntry]:
        """List all configurations across all tenants."""
        results = []

        for config_id, versions in self._storage.items():
            if not versions:
                continue

            latest_version = max(versions.keys())
            entry = versions[latest_version]

            # Filter by scope
            if scope is not None and entry.scope != scope:
                continue

            # Filter by service
            if service is not None and entry.service != service:
                continue

            # Filter by config_key suffix, as the store's selection does
            if config_key_suffix is not None and not entry.config_key.endswith(
                config_key_suffix
            ):
                continue

            results.append(entry)

        return results

    def delete_config(
        self,
        tenant_id: str,
        scope: ConfigScope,
        service: str,
        config_key: str,
    ) -> bool:
        """Delete all versions of a configuration entry.

        Version-one immutable records share the coordinates' documents in
        VespaConfigStore, so they are deleted with them here too.
        """
        config_id = f"{tenant_id}:{scope.value}:{service}:{config_key}"
        immutable_key = (tenant_id, scope, service, config_key)

        with self._lock:
            deleted = self._storage.pop(config_id, None) is not None
            if self._immutable.pop(immutable_key, None) is not None:
                self._immutable_order.remove(immutable_key)
                deleted = True
            return deleted

    def export_configs(
        self,
        tenant_id: str,
        include_history: bool = False,
    ) -> Dict[str, Any]:
        """Export all configurations for a tenant."""
        result = {"tenant_id": tenant_id, "configs": []}

        for config_id, versions in self._storage.items():
            if not versions:
                continue

            # Check if any version belongs to this tenant
            sample = next(iter(versions.values()))
            if sample.tenant_id != tenant_id or sample.scope == ConfigScope.SCHEMA:
                continue

            if include_history:
                for entry in versions.values():
                    result["configs"].append(entry.to_dict())
            else:
                latest_version = max(versions.keys())
                result["configs"].append(versions[latest_version].to_dict())

        return result

    def import_configs(
        self,
        tenant_id: str,
        configs: Dict[str, Any],
    ) -> int:
        """Import configurations under the requested tenant.

        The destination belongs to the call: tenant ids carried by the
        payload are ignored, so an export taken from one tenant restores
        into whichever tenant the caller names. Schema-scope rows are refused
        before any write, and a row that cannot be written leaves the store as
        it was before the import, as ``VespaConfigStore.import_configs`` does.
        """
        schema_rows = [
            f"{entry.get('service')}/{entry.get('config_key')}"
            for entry in configs.get("configs", [])
            if isinstance(entry, dict)
            and entry.get("scope") == ConfigScope.SCHEMA.value
        ]
        if schema_rows:
            raise ValueError(
                f"Configuration import for tenant {tenant_id} refused: schema rows "
                "record deployments made by the schema registry and are not "
                f"importable: {', '.join(schema_rows)}"
            )
        config_entries = configs.get("configs", [])
        with self._lock:
            before = {
                config_id: dict(versions)
                for config_id, versions in self._storage.items()
            }
            for index, config_data in enumerate(config_entries):
                try:
                    self.set_config(
                        tenant_id=tenant_id,
                        scope=ConfigScope(config_data["scope"]),
                        service=config_data["service"],
                        config_key=config_data["config_key"],
                        config_value=config_data["config_value"],
                    )
                except Exception as error:
                    written = sum(
                        len(versions) - len(before.get(config_id, {}))
                        for config_id, versions in self._storage.items()
                    )
                    self._storage = before
                    label = (
                        f"{config_data.get('service')}/{config_data.get('config_key')}"
                        if isinstance(config_data, dict)
                        else f"index {index}"
                    )
                    raise RuntimeError(
                        f"Configuration import for tenant {tenant_id} failed at row "
                        f"{index + 1} of {len(config_entries)} ({label}): {error}; "
                        f"removed {written} of the {written} versions it had written"
                    ) from error

            return len(config_entries)

    def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        total_entries = sum(len(v) for v in self._storage.values())
        tenants = set()
        for versions in self._storage.values():
            for entry in versions.values():
                tenants.add(entry.tenant_id)

        return {
            "total_configs": len(self._storage),
            "total_versions": total_entries,
            "tenants": len(tenants),
            "backend": "memory",
        }

    def health_check(self) -> bool:
        """Check if storage is healthy."""
        return self._initialized


def register_deployed_schema(config_manager, tenant_id: str, base_schema_name: str):
    """Record a deployed tenant schema through the production registry write.

    Servability reads deployment from the schema registry rows, so a test that
    needs a profile to be servable writes the row the deploy path writes.
    ``register_schema`` never touches the backend, so the registry is built
    with placeholders for the two dependencies it does not use here.
    """
    from types import SimpleNamespace

    from cogniverse_core.common.tenant_utils import canonical_tenant_id
    from cogniverse_core.registries.schema_registry import SchemaRegistry

    full_schema_name = (
        f"{base_schema_name}_{canonical_tenant_id(tenant_id).replace(':', '_')}"
    )
    SchemaRegistry(
        config_manager=config_manager,
        backend=SimpleNamespace(),
        schema_loader=SimpleNamespace(),
    ).register_schema(
        tenant_id=tenant_id,
        base_schema_name=base_schema_name,
        full_schema_name=full_schema_name,
        schema_definition='{"name": "%s"}' % full_schema_name,
        config={"profile": base_schema_name},
    )


def unregister_deployed_schema(
    config_manager, tenant_id: str, base_schema_name: str
) -> None:
    """Mark a row ``register_deployed_schema`` wrote as deleted, through the
    production registry write, so a later deploy on the same backend never
    tries to reconstruct its placeholder definition."""
    from types import SimpleNamespace

    from cogniverse_core.registries.schema_registry import SchemaRegistry

    SchemaRegistry(
        config_manager=config_manager,
        backend=SimpleNamespace(),
        schema_loader=SimpleNamespace(),
    ).unregister_schema(tenant_id, base_schema_name)


def serve_listed_profiles_as_backend_config(config_manager) -> None:
    """Make a ConfigManager double's backend config carry the profiles its
    ``list_backend_profiles`` returns at call time, as the real manager's
    does: the tenant's profile catalog merges that config over the shipped
    profiles. The system tenant stores none."""
    from cogniverse_core.common.tenant_utils import SYSTEM_TENANT_ID
    from cogniverse_foundation.config.unified_config import BackendConfig

    def backend_config(tenant_id=None, service="backend"):
        if tenant_id == SYSTEM_TENANT_ID:
            return BackendConfig(tenant_id=tenant_id)
        return BackendConfig(
            tenant_id=tenant_id,
            profiles=dict(config_manager.list_backend_profiles.return_value),
        )

    config_manager.get_backend_config.side_effect = backend_config


def store_profile_types(config_manager, types: dict) -> None:
    """Have a ConfigManager double store one profile per name with the given
    declared type, served through its backend config as the real manager
    serves a tenant's stored profiles."""
    from cogniverse_foundation.config.unified_config import BackendProfileConfig

    config_manager.list_backend_profiles.return_value = {
        name: BackendProfileConfig(profile_name=name, type=profile_type)
        for name, profile_type in types.items()
    }
    serve_listed_profiles_as_backend_config(config_manager)


def serve_every_shipped_profile(config_manager, tenants, service_url: str) -> None:
    """Have a ConfigManager double serve every shipped profile to each of
    ``tenants``: stored, its schema deployed, and its embedding service
    resolving to ``service_url`` in the double's system config."""
    import json
    from pathlib import Path

    from cogniverse_foundation.config.unified_config import (
        BackendProfileConfig,
        profile_base_schema_name,
        profile_embedding_service,
    )

    shipped = json.loads(
        (Path(__file__).resolve().parents[2] / "configs" / "config.json").read_text()
    )["backend"]["profiles"]
    profiles = {
        name: BackendProfileConfig.from_dict(name, data)
        for name, data in shipped.items()
    }
    config_manager.get_system_config.return_value.inference_service_urls.update(
        {
            service: service_url
            for data in shipped.values()
            for service in [profile_embedding_service(data)]
            if service
        }
    )
    config_manager.list_backend_profiles.return_value = dict(profiles)
    serve_listed_profiles_as_backend_config(config_manager)
    store = InMemoryConfigStore()
    store.initialize()
    config_manager.store = store
    for tenant_id in tenants:
        for name, data in shipped.items():
            register_deployed_schema(
                config_manager, tenant_id, profile_base_schema_name(name, data)
            )


class InMemoryAdapterStore(AdapterStore):
    """Dict-backed AdapterStore holding documents in the Vespa field shape."""

    def __init__(self) -> None:
        self._docs: Dict[str, Dict[str, Any]] = {}
        self._lock = RLock()

    def initialize(self) -> None:
        return None

    def save_adapter(self, metadata: Dict[str, Any]) -> str:
        with self._lock:
            self._docs[metadata["adapter_id"]] = dict(metadata)
        return metadata["adapter_id"]

    def get_adapter(self, adapter_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            doc = self._docs.get(adapter_id)
        return {"fields": dict(doc)} if doc else None

    def list_adapters(
        self,
        tenant_id: Optional[str] = None,
        agent_type: Optional[str] = None,
        model_type: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        wanted = {
            "tenant_id": tenant_id,
            "agent_type": agent_type,
            "model_type": model_type,
            "status": status,
        }
        with self._lock:
            docs = [
                {"fields": dict(doc)}
                for doc in self._docs.values()
                if all(v is None or doc.get(k) == v for k, v in wanted.items())
            ]
        return docs[:limit]

    def get_active_adapter(
        self, tenant_id: str, agent_type: str
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            for doc in self._docs.values():
                if (
                    doc["tenant_id"] == tenant_id
                    and doc["agent_type"] == agent_type
                    and doc["is_active"] == 1
                ):
                    return {"fields": dict(doc)}
        return None

    def set_active(self, adapter_id: str, tenant_id: str, agent_type: str) -> None:
        with self._lock:
            for doc in self._docs.values():
                if doc["tenant_id"] == tenant_id and doc["agent_type"] == agent_type:
                    doc["is_active"] = 0
                    doc["status"] = "inactive"
            self._docs[adapter_id]["is_active"] = 1
            self._docs[adapter_id]["status"] = "active"

    def deactivate_adapter(self, adapter_id: str) -> None:
        with self._lock:
            self._docs[adapter_id]["is_active"] = 0
            self._docs[adapter_id]["status"] = "inactive"

    def deprecate_adapter(self, adapter_id: str) -> None:
        with self._lock:
            self._docs[adapter_id]["is_active"] = 0
            self._docs[adapter_id]["status"] = "deprecated"

    def delete_adapter(self, adapter_id: str) -> bool:
        with self._lock:
            return self._docs.pop(adapter_id, None) is not None

    def health_check(self) -> bool:
        return True

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"total_adapters": len(self._docs)}
