"""
Schema Registry - Tracks deployed schemas across tenants

Facade over ConfigManager that provides schema-specific operations.
Ensures all schemas are tracked and can be redeployed together.
"""

import hashlib
import json
import logging
import threading
import weakref
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple

from cogniverse_core.common.tenant_utils import (
    SYSTEM_TENANT_ID,
    TenantDeletedError,
    canonical_tenant_id,
    raise_if_tenant_deleted,
)
from cogniverse_core.registries.exceptions import (
    BackendDeploymentError,
    RegistryConflictError,
    RegistryStorageError,
    SchemaChangeRefusedError,
    SchemaConvergenceError,
    SchemaLoadError,
    SchemaRegistryInitializationError,
    SchemaRevisionConflictError,
)
from cogniverse_core.registries.schema_deploy_lease import (
    LeaseWaitTimeout,
    SchemaDeployLease,
)
from cogniverse_core.registries.schema_deployment_intents import SchemaDeploymentIntents
from cogniverse_foundation.caching.refreshing_cache import RefreshingCache
from cogniverse_sdk.interfaces.config_store import ConfigScope
from cogniverse_sdk.interfaces.schema_loader import SchemaNotFoundException

logger = logging.getLogger(__name__)

_SCHEMA_INTENT_GRACE_S = 90

# ConfigStore service the registry rows and the deployment journal live under.
SCHEMA_REGISTRY_SERVICE = "schema_registry"
# ConfigStore service, under the system tenant, holding one record per tenant
# schema whose redeploy to the shipped definition the backend refused.
SCHEMA_REFUSALS_SERVICE = "schema_migration_refusals"

# Age at which a DeployedSchemaNames entry is re-read on a background thread
# while it keeps answering.
DEPLOYED_SCHEMAS_REFRESH_S = 15.0
# Oldest entry that answers True: how long another process's deletion can go
# unseen here.
DEPLOYED_SCHEMAS_MAX_STALENESS_S = 30.0
# Most tenants one DeployedSchemaNames holds.
DEPLOYED_SCHEMAS_MAX_TENANTS = 512


def _same_definition(stored: str, shipped: str) -> bool:
    """Whether a registered schema definition matches the shipped one."""
    try:
        return json.loads(stored) == json.loads(shipped)
    except (TypeError, ValueError):
        return False


def _definition_digest(definition: str) -> str:
    """SHA-256 of a schema definition's canonical JSON."""
    canonical = json.dumps(
        json.loads(definition), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class SchemaInfo:
    """Information about a deployed schema"""

    tenant_id: str
    base_schema_name: str
    full_schema_name: str
    schema_definition: str
    config: Dict[str, Any]
    deployment_time: str


@dataclass(frozen=True)
class SchemaRefusal:
    """A tenant schema whose redeploy to the shipped definition the backend
    refused (``SchemaChangeRefusedError``); nothing of it was applied."""

    tenant_id: str
    base_schema_name: str
    schema_name: str
    error: str
    refused_at: str


@dataclass(frozen=True)
class DriftedSchema:
    """A registered tenant schema whose definition differs from the shipped
    one, with the refusal recorded for redeploying it to that definition."""

    tenant_id: str
    base_schema_name: str
    schema_name: str
    refusal: Optional[SchemaRefusal]


@dataclass(frozen=True)
class DriftedSchemaRedeploy:
    """Outcome of :meth:`SchemaRegistry.redeploy_drifted_schemas`."""

    redeployed: List[str]
    refused: List[SchemaRefusal]
    # Drifted schemas left undeployed because the caller asked to stop.
    skipped: List[str] = field(default_factory=list)
    # Drifted schemas left undeployed because their tenant is marked deleted.
    deleted: List[str] = field(default_factory=list)


def _schema_info(row: Dict[str, Any]) -> SchemaInfo:
    return SchemaInfo(
        tenant_id=row["tenant_id"],
        base_schema_name=row["base_schema_name"],
        full_schema_name=row["full_schema_name"],
        schema_definition=row["schema_definition"],
        config=row.get("config", {}),
        deployment_time=row["deployment_time"],
    )


def _read_registered_schemas(config_manager) -> Dict[tuple, SchemaInfo]:
    """Every tenant's registered schema, keyed by (tenant, base schema).

    Raises SchemaRegistryInitializationError when storage cannot be read.
    """
    try:
        rows = config_manager.store.list_all_configs(
            scope=ConfigScope.SCHEMA, service=SCHEMA_REGISTRY_SERVICE
        )
    except Exception as exc:
        message = (
            "Cannot initialize SchemaRegistry: failed to read schema storage: "
            f"{type(exc).__name__}: {exc}"
        )
        logger.error(message)
        raise SchemaRegistryInitializationError(message) from exc
    return {
        (row.config_value["tenant_id"], row.config_value["base_schema_name"]): (
            _schema_info(row.config_value)
        )
        for row in rows
        if not row.config_value.get("deleted", False)
    }


def _shipped_definition(schema_loader, info: SchemaInfo) -> Optional[str]:
    """The definition ``schema_loader`` ships for ``info``'s base schema,
    named for its tenant, or None when the loader does not ship it."""
    try:
        definition = schema_loader.load_schema(info.base_schema_name)
    except SchemaNotFoundException:
        return None
    return json.dumps({**definition, "name": info.full_schema_name})


def _drifted(infos: List[SchemaInfo], schema_loader) -> List[Tuple[SchemaInfo, str]]:
    """Each registered schema whose definition differs from the one
    ``schema_loader`` ships, with that shipped definition named for it.

    A schema the loader does not ship has nothing to differ from and is left
    out; any other loader failure raises.
    """
    drifted = []
    for info in infos:
        shipped = _shipped_definition(schema_loader, info)
        if shipped is not None and not _same_definition(
            info.schema_definition, shipped
        ):
            drifted.append((info, shipped))
    return drifted


def _refusal_records(store) -> list:
    return store.list_configs(
        tenant_id=SYSTEM_TENANT_ID,
        scope=ConfigScope.SCHEMA,
        service=SCHEMA_REFUSALS_SERVICE,
    )


def _delete_refusal(store, tenant_id: str, schema_name: str) -> bool:
    """Delete the recorded refusal of a tenant schema; False when it could
    not be. A failure is logged at ERROR and not raised: the record stays for
    the next migration run, which removes every refusal whose schema no
    longer drifts."""
    try:
        store.delete_config(
            tenant_id=SYSTEM_TENANT_ID,
            scope=ConfigScope.SCHEMA,
            service=SCHEMA_REFUSALS_SERVICE,
            config_key=schema_name,
        )
    except Exception as exc:
        logger.error(
            f"Cannot delete the recorded migration refusal of '{schema_name}' for "
            f"tenant '{tenant_id}' ({type(exc).__name__}: {exc}); the next "
            "migration removes it"
        )
        return False
    return True


def delete_tenant_refusals(config_manager, tenant_id: str) -> bool:
    """Delete every recorded migration refusal of ``tenant_id``'s schemas;
    False when one could not be read or deleted.

    The tenant delete calls it once the tenant's schemas are dropped. It never
    raises: a refusal it cannot read or delete is logged at ERROR and stays
    until the next migration run or the delete's retry removes it.
    """
    tenant_id = canonical_tenant_id(tenant_id)
    store = config_manager.store
    try:
        records = _refusal_records(store)
    except Exception as exc:
        logger.error(
            f"Cannot read the recorded migration refusals of tenant '{tenant_id}' "
            f"({type(exc).__name__}: {exc}); the next migration removes them"
        )
        return False
    return all(
        [
            _delete_refusal(store, tenant_id, record.config_key)
            for record in records
            if record.config_value.get("tenant_id") == tenant_id
        ]
    )


def drifted_schemas(config_manager, schema_loader) -> List[DriftedSchema]:
    """Every registered tenant schema whose definition differs from the one
    ``schema_loader`` ships, ordered by tenant and schema name.

    Each carries the refusal the drift migration recorded for redeploying it
    to this shipped definition. Without one, the migration has not reached
    it yet, or what it was refused was another shipped definition. A storage
    read failure raises, never an empty listing.
    """
    registered = _read_registered_schemas(config_manager).values()
    try:
        records = _refusal_records(config_manager.store)
    except Exception as exc:
        raise RegistryStorageError(
            f"Cannot read schema migration refusals: {type(exc).__name__}: {exc}"
        ) from exc
    refusals = {record.config_key: record.config_value for record in records}
    listed = []
    for info, shipped in _drifted(list(registered), schema_loader):
        record = refusals.get(info.full_schema_name)
        refusal = None
        if (
            record is not None
            and record["tenant_id"] == info.tenant_id
            and record["definition_sha256"] == _definition_digest(shipped)
        ):
            refusal = SchemaRefusal(
                tenant_id=record["tenant_id"],
                base_schema_name=record["base_schema_name"],
                schema_name=record["schema_name"],
                error=record["error"],
                refused_at=record["refused_at"],
            )
        listed.append(
            DriftedSchema(
                tenant_id=info.tenant_id,
                base_schema_name=info.base_schema_name,
                schema_name=info.full_schema_name,
                refusal=refusal,
            )
        )
    return sorted(listed, key=lambda drifted: (drifted.tenant_id, drifted.schema_name))


class TenantSchemaNames(frozenset):
    """Base schema names a tenant has deployed, activations in flight
    included. ``registered`` is those whose registry row has landed: the
    schemas a query can name."""

    registered: frozenset[str]

    def __new__(cls, registered=(), activating=()):
        registered = frozenset(registered)
        names = super().__new__(cls, (*registered, *activating))
        names.registered = registered
        return names


def tenant_deployed_schema_names(config_manager, tenant_id: str) -> TenantSchemaNames:
    """Base schema names the tenant has deployed, activations in flight included.

    A registry row records a completed deployment; a pending deployment intent
    is a full schema name whose activation this tenant owns right now, seconds
    before its row lands. Both reads are narrowed to this tenant at the store:
    this runs on the serving path, and carrying every tenant's rows back to
    filter them here is work the request pays for other tenants. A storage read
    failure raises rather than answering with a smaller set: one outage would
    otherwise report every one of the tenant's schemas as undeployed.
    """
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    tenant_id = canonical_tenant_id(tenant_id)
    store = config_manager.store
    try:
        rows = store.list_configs(
            tenant_id=tenant_id,
            scope=ConfigScope.SCHEMA,
            service=SCHEMA_REGISTRY_SERVICE,
        )
    except Exception as exc:
        raise RegistryStorageError(
            f"Cannot read deployed schemas for tenant {tenant_id!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    return TenantSchemaNames(
        registered=(
            row.config_value["base_schema_name"]
            for row in rows
            if row.config_value.get("tenant_id") == tenant_id
            and not row.config_value.get("deleted", False)
        ),
        activating=(
            record["registration"]["base_schema_name"]
            for record in SchemaDeploymentIntents(store).pending_for_tenant(tenant_id)
        ),
    )


class DeployedSchemaNames:
    """Whether a tenant has a base schema deployed, held per tenant.

    ``reader(tenant_id, base_schema_name)``. A tenant's entry holds only
    deployed names. A name in it answers True with no read until
    ``refresh_after_s`` after the read that produced it began; until
    ``max_staleness_s`` it still answers True while one background read
    replaces the entry, so the caller never waits on that read. A name missing
    from the entry, or an entry ``max_staleness_s`` old, re-reads the store on
    the caller's thread before answering, so a deployment by any process is
    visible to the next call and a refusal is never served from memory. Every
    schema-registry row or deployment-intent write in this process drops the
    written tenant's entry from every reader
    (``invalidate_deployed_schema_names``), so ``max_staleness_s`` bounds only
    how long another process's deletion keeps answering True. Concurrent reads
    for one tenant share one store read; a failed read raises to each caller
    waiting on it and caches nothing. A failed background read is logged and
    the entry keeps answering until ``max_staleness_s``.

    ``names(tenant_id)`` is every name the tenant has deployed, as the entry
    holds it: a caller that asks about several schemas, most of which the
    tenant lacks, reads at most once. A name deployed or deleted by another
    process is in or out of it within ``max_staleness_s``.
    ``registered(tenant_id)`` is the names in it whose registry row has
    landed.
    """

    _live: ClassVar["weakref.WeakSet[DeployedSchemaNames]"] = weakref.WeakSet()
    _live_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        config_manager,
        refresh_after_s: float = DEPLOYED_SCHEMAS_REFRESH_S,
        max_staleness_s: float = DEPLOYED_SCHEMAS_MAX_STALENESS_S,
    ) -> None:
        self._config_manager = config_manager
        self._names: RefreshingCache[str, TenantSchemaNames] = RefreshingCache(
            name="deployed-schemas",
            refresh_after_s=refresh_after_s,
            max_staleness_s=max_staleness_s,
            max_entries=DEPLOYED_SCHEMAS_MAX_TENANTS,
            keep=bool,
        )
        with DeployedSchemaNames._live_lock:
            DeployedSchemaNames._live.add(self)

    @property
    def config_manager(self):
        return self._config_manager

    @property
    def refresh_after_s(self) -> float:
        return self._names.refresh_after_s

    @property
    def max_staleness_s(self) -> float:
        return self._names.max_staleness_s

    def __call__(self, tenant_id: str, base_schema_name: str) -> bool:
        tenant_id = canonical_tenant_id(tenant_id)
        names = self._names.get(
            tenant_id,
            lambda: tenant_deployed_schema_names(self._config_manager, tenant_id),
            accept=lambda held: base_schema_name in held,
        )
        return base_schema_name in names

    def names(self, tenant_id: str) -> TenantSchemaNames:
        """The tenant's deployed base schema names, from its entry while that
        is younger than ``max_staleness_s``; a tenant with none is read on
        every call."""
        tenant_id = canonical_tenant_id(tenant_id)
        return self._names.get(
            tenant_id,
            lambda: tenant_deployed_schema_names(self._config_manager, tenant_id),
        )

    def registered(self, tenant_id: str) -> frozenset[str]:
        """The names of ``names(tenant_id)`` whose registry row has landed."""
        return self.names(tenant_id).registered

    def invalidate(self, tenant_id: str) -> None:
        """Drop the tenant's entry and detach any read in flight for it."""
        tenant_id = canonical_tenant_id(tenant_id)
        self._names.invalidate(lambda key: key == tenant_id)


def invalidate_deployed_schema_names(tenant_id: str) -> None:
    """Drop the tenant's entry from every DeployedSchemaNames in this process."""
    with DeployedSchemaNames._live_lock:
        readers = list(DeployedSchemaNames._live)
    for reader in readers:
        reader.invalidate(tenant_id)


class SchemaRegistry:
    """
    Registry for tracking deployed schemas.

    Facade over ConfigManager that provides schema-specific operations.
    Ensures all schemas are tracked and can be redeployed together.

    This prevents the critical schema wipeout bug where deploying a new schema
    would inadvertently delete all existing schemas from Vespa.

    Usage:
        from cogniverse_foundation.config.utils import create_default_config_manager
        config_manager = create_default_config_manager()
        registry = SchemaRegistry(config_manager, backend, schema_loader)

        # Register a newly deployed schema
        registry.register_schema(
            tenant_id="test_tenant",
            base_schema_name="video_colpali_smol500_mv_frame",
            full_schema_name="video_colpali_smol500_mv_frame_test_tenant",
            schema_definition=str(schema),
            config={"profile": "video_colpali_smol500_mv_frame"}
        )

        # Get all schemas for a tenant before redeployment
        schemas = registry.get_tenant_schemas("test_tenant")

        # Check if schema already deployed
        exists = registry.schema_exists("test_tenant", "video_colpali_smol500_mv_frame")
    """

    # Serializes deploy→register across every registry instance in the
    # process. Vespa activation (deploy_schemas) makes a schema live seconds
    # before it is recorded in the ConfigStore (register_schema); a concurrent
    # deploy that observed the live-but-unregistered schema in that gap would
    # treat it as an orphan. Holding this lock across both steps closes the gap.
    _deploy_lock = threading.RLock()
    # Serializes startup reads so concurrent backend initialization does not
    # stampede the shared storage read.
    _storage_read_lock = threading.RLock()

    def __init__(self, config_manager, backend, schema_loader):
        """
        Initialize SchemaRegistry with required dependencies.

        All parameters are REQUIRED - no optional dependencies.
        Fail fast at construction if dependencies are missing.

        Args:
            config_manager: ConfigManager instance (REQUIRED)
            backend: Backend instance for schema deployment (REQUIRED)
            schema_loader: SchemaLoader instance for loading schema definitions (REQUIRED)

        Raises:
            ValueError: If any required parameter is None
            SchemaRegistryInitializationError: If schema loading fails
        """
        if config_manager is None:
            raise ValueError("config_manager is required")
        if backend is None:
            raise ValueError("backend is required")
        if schema_loader is None:
            raise ValueError("schema_loader is required")

        self._config_manager = config_manager
        self._backend = backend
        self._schema_loader = schema_loader
        self._deployment_intents = SchemaDeploymentIntents(config_manager.store)

        # In-memory registry of all deployed schemas
        # Key: (tenant_id, base_schema_name), Value: SchemaInfo
        self._schemas: Dict[tuple, SchemaInfo] = {}

        # Load all previously deployed schemas from persistent storage
        self._load_schemas_from_storage()

    def _load_schemas_from_storage(self):
        """
        Load all schemas from ConfigManager into in-memory registry on startup.

        Behavior:
        - Empty storage is valid and loads as an empty registry.
        - A genuine HTTP 404 from the storage read is normalized by the store.
        - Storage failures are wrapped once with SchemaRegistry context.

        Raises:
            SchemaRegistryInitializationError: If storage cannot be read
        """
        with SchemaRegistry._storage_read_lock:
            # A fresh dict so a peer's deletions are reflected on reload,
            # swapped in only after a successful load so a failure keeps the
            # existing cache rather than wiping it.
            loaded = _read_registered_schemas(self._config_manager)
            self._schemas = loaded
            logger.info(f"Loaded {len(loaded)} schemas from storage")

    def register_schema(
        self,
        tenant_id: str,
        base_schema_name: str,
        full_schema_name: str,
        schema_definition: str,
        config: Optional[Dict[str, Any]] = None,
        deployment_time: Optional[str] = None,
        expected_version: Optional[int] = None,
    ) -> None:
        """
        Register a newly deployed schema.

        Args:
            tenant_id: Tenant identifier
            base_schema_name: Original schema name (e.g., 'video_colpali_smol500_mv_frame')
            full_schema_name: Tenant-scoped schema name (e.g., 'video_colpali_smol500_mv_frame_test_tenant')
            schema_definition: Full .sd file content as string
            config: Optional schema configuration
            deployment_time: Original intent timestamp when completing a deployment
            expected_version: Conditional registration version; zero requires absence

        Example:
            registry.register_schema(
                tenant_id="test_tenant",
                base_schema_name="video_colpali_smol500_mv_frame",
                full_schema_name="video_colpali_smol500_mv_frame_test_tenant",
                schema_definition=str(schema),
                config={"profile": "video_colpali_smol500_mv_frame"}
            )
        """

        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        # Canonicalize so register/lookup/deploy paths converge on the
        # same storage key (matches deploy_schema's canonicalization).
        tenant_id = canonical_tenant_id(tenant_id)

        logger.info(
            f"Registering schema '{base_schema_name}' for tenant '{tenant_id}' "
            f"(full name: '{full_schema_name}')"
        )

        # Store schema metadata using generic ConfigManager storage
        config_key = f"schema_{base_schema_name}"
        if deployment_time is None:
            deployment_time = datetime.now(timezone.utc).isoformat()

        value = {
            "tenant_id": tenant_id,
            "base_schema_name": base_schema_name,
            "full_schema_name": full_schema_name,
            "schema_definition": schema_definition,
            "config": config or {},
            "deployment_time": deployment_time,
        }

        coordinates = {
            "tenant_id": tenant_id,
            "scope": ConfigScope.SCHEMA,
            "service": SCHEMA_REGISTRY_SERVICE,
            "config_key": config_key,
        }
        try:
            if expected_version is None:
                self._config_manager.store.set_config(**coordinates, config_value=value)
            else:
                saved = self._config_manager.store.compare_and_set_config(
                    **coordinates, config_value=value, expected_version=expected_version
                )
                if saved is None:
                    current = self._config_manager.store.get_config(**coordinates)
                    if current is None or current.config_value != value:
                        raise RegistryConflictError(
                            f"Registration of {full_schema_name!r} conflicted with a newer registry revision"
                        )
        finally:
            invalidate_deployed_schema_names(tenant_id)

        # Add to in-memory registry
        key = (tenant_id, base_schema_name)
        self._schemas[key] = SchemaInfo(
            tenant_id=tenant_id,
            base_schema_name=base_schema_name,
            full_schema_name=full_schema_name,
            schema_definition=schema_definition,
            config=config or {},
            deployment_time=deployment_time,
        )

    def _validate_tenant_id(self, tenant_id: str) -> None:
        """
        Validate tenant ID format.

        Args:
            tenant_id: Tenant identifier to validate

        Raises:
            ValueError: If tenant_id is invalid
            TypeError: If tenant_id is not a string
        """
        if not tenant_id:
            raise ValueError("tenant_id is required")
        if not isinstance(tenant_id, str):
            raise TypeError(f"tenant_id must be string, got {type(tenant_id)}")

        # No hyphens: the tenant id becomes part of the Vespa schema name
        # ([a-zA-Z0-9_] only) and sanitizing "-"→"_" would collide distinct
        # tenants (acme-corp vs acme_corp → same schema). Matches the
        # tenant-creation contract (validate_tenant_name / validate_org_id).
        # The ':' separates the org:tenant canonical form.
        import re

        if not re.match(r"^[a-zA-Z0-9_:]+$", tenant_id):
            raise ValueError(
                f"Invalid tenant_id '{tenant_id}': only alphanumeric, underscore, "
                "and colon allowed"
            )

    def _validate_schema_name(self, schema_name: str) -> None:
        """
        Validate schema name format.

        Args:
            schema_name: Schema name to validate

        Raises:
            ValueError: If schema_name is invalid
            TypeError: If schema_name is not a string
        """
        if not schema_name:
            raise ValueError("schema_name is required")
        if not isinstance(schema_name, str):
            raise TypeError(f"schema_name must be string, got {type(schema_name)}")

    def _rollback_deployment(
        self, previous_schemas: List[Dict[str, Any]], failed_schema_name: str
    ) -> None:
        """
        Rollback failed schema deployment by re-deploying previous schema set.

        This method is called when backend deployment succeeds but ConfigStore
        registration fails. It restores the backend to its previous state by
        re-deploying the old schema list (without the failed schema).

        The rollback uses backend.deploy_schemas() with the old list, which
        implicitly removes the newly deployed schema. This maintains consistency
        between backend and ConfigStore.

        Args:
            previous_schemas: List of schema definitions that existed before deployment
            failed_schema_name: Name of schema that failed registration (for logging)

        Note:
            Rollback is best-effort. If rollback fails, manual intervention is required.
            The system logs detailed error information to aid recovery.
        """
        logger.warning(
            f"Rolling back deployment of '{failed_schema_name}'. "
            f"Re-deploying {len(previous_schemas)} previous schemas."
        )

        try:
            # Re-deploy previous schema set (removes failed schema implicitly)
            success = self._backend.deploy_schemas(
                [{**schema, "carried": True} for schema in previous_schemas],
                restoring=True,
            )
            if success:
                logger.info(
                    f"Successfully rolled back '{failed_schema_name}'. "
                    f"Backend state restored to {len(previous_schemas)} schemas."
                )
            else:
                logger.error(
                    f"Rollback of '{failed_schema_name}' reported failure. "
                    f"Backend state may be inconsistent. Manual intervention required."
                )
        except Exception as e:
            logger.error(
                f"Rollback of '{failed_schema_name}' failed with exception: {e}. "
                f"Backend state is inconsistent. Manual intervention required. "
                f"Expected schemas: {[s['name'] for s in previous_schemas]}"
            )

    def redeploy_drifted_schemas(
        self,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> DriftedSchemaRedeploy:
        """Redeploy every tenant schema registered with a definition other
        than the one the schema loader ships.

        A release that changes a shipped schema otherwise leaves each tenant's
        copy to whichever request first ensures it, which then redeploys the
        application package from the request path. A schema the loader does
        not ship is left alone. Each drifted tenant gets one normal deploy of
        all its drifted schemas, under the backend's deployment lease from the
        decision through the registration: which schemas still differ is read
        again from the stored rows inside the lease, so one a peer redeployed
        or deleted meanwhile is not deployed, and no other deployer builds a
        package from the registry while this tenant's new definitions are live
        but not yet registered. A package the backend refuses
        (``SchemaChangeRefusedError``) is deployed again one schema at a time,
        so the tenant's other schemas still land; each schema refused on its
        own is left as it is, logged, recorded under the
        ``SCHEMA_REFUSALS_SERVICE`` of the system tenant (read by
        :func:`drifted_schemas`) and reported in ``refused``. Any other error
        propagates, including the ``LeaseWaitTimeout`` of a lease a peer held
        for the whole wait, and nothing is recorded against a tenant for it:
        a later call reads the drift again. A tenant marked deleted, whose
        delete has not completed, is never redeployed: ``deploy_schemas``
        refuses it, its drifted schemas are reported in ``deleted`` and the
        other tenants still migrate. ``should_stop`` is asked before each
        tenant's redeploy; once it answers True no further redeploy starts,
        and the drifted schemas left are reported in ``skipped``. A call that
        reaches the end removes every recorded refusal whose schema is no
        longer registered with a drifted definition (see
        :meth:`_remove_stale_refusals`).
        """
        by_tenant: Dict[str, List[str]] = {}
        for info, _ in _drifted(
            self._get_all_schemas(strict=True), self._schema_loader
        ):
            by_tenant.setdefault(info.tenant_id, []).append(info.base_schema_name)
        tenants = list(by_tenant.items())
        redeployed: List[str] = []
        refused: List[SchemaRefusal] = []
        deleted: List[str] = []
        for position, (tenant_id, bases) in enumerate(tenants):
            if should_stop is not None and should_stop():
                skipped = [
                    self._full_name(tenant, base)
                    for tenant, left in tenants[position:]
                    for base in left
                ]
                logger.info(
                    f"Stopped before redeploying {len(skipped)} drifted "
                    f"schema(s): {skipped}"
                )
                return DriftedSchemaRedeploy(
                    redeployed=redeployed,
                    refused=refused,
                    skipped=skipped,
                    deleted=deleted,
                )
            try:
                with self._backend.deployment_lease():
                    names, refusals = self._redeploy_drifted(tenant_id, bases)
            except TenantDeletedError:
                left = [self._full_name(tenant_id, base) for base in bases]
                logger.info(
                    f"Tenant '{canonical_tenant_id(tenant_id)}' is marked deleted; "
                    f"its drifted schemas {left} are left undeployed"
                )
                deleted.extend(left)
                continue
            redeployed.extend(names)
            refused.extend(refusals)
        self._remove_stale_refusals()
        return DriftedSchemaRedeploy(
            redeployed=redeployed, refused=refused, deleted=deleted
        )

    def _remove_stale_refusals(self) -> None:
        """Delete each recorded refusal whose schema is no longer registered
        with a definition other than the shipped one: the schema has since
        migrated, or it or its tenant was deleted.

        Decided and deleted under the deployment lease, which every refusal
        is recorded under, so a refusal a peer records meanwhile is never
        taken for a stale one. Nothing here raises: a read or a delete that
        fails is logged at ERROR and the refusal stays for the next run.
        """
        store = self._config_manager.store
        try:
            if not _refusal_records(store):
                return
            with self._backend.deployment_lease():
                records = _refusal_records(store)
                drifted = {
                    (info.tenant_id, info.full_schema_name)
                    for info, _ in _drifted(
                        self._get_all_schemas(strict=True), self._schema_loader
                    )
                }
                for record in records:
                    tenant_id = record.config_value.get("tenant_id")
                    if (tenant_id, record.config_key) not in drifted:
                        _delete_refusal(store, tenant_id, record.config_key)
        except Exception as exc:
            logger.error(
                f"Stale recorded migration refusals were not removed "
                f"({type(exc).__name__}: {exc}); the next migration removes them"
            )

    @staticmethod
    def _full_name(tenant_id: str, base_schema_name: str) -> str:
        return f"{base_schema_name}_{canonical_tenant_id(tenant_id).replace(':', '_')}"

    def _redeploy_drifted(
        self, tenant_id: str, bases: List[str]
    ) -> Tuple[List[str], List[SchemaRefusal]]:
        """Deploy those of ``bases`` whose stored row still differs from the
        shipped definition, as one package. Runs under the deployment lease."""
        shipped: Dict[str, str] = {}
        for base in bases:
            stored = self._stored_schema(tenant_id, base)
            if stored is None:
                continue
            definition = _shipped_definition(self._schema_loader, stored)
            if definition is not None and not _same_definition(
                stored.schema_definition, definition
            ):
                shipped[base] = definition
        if not shipped:
            return [], []
        drifted = list(shipped)
        logger.info(
            f"Redeploying {[self._full_name(tenant_id, base) for base in drifted]} "
            f"for tenant '{tenant_id}' to the shipped definitions"
        )
        try:
            return (
                self.deploy_schemas(tenant_id, drifted, require_registered=True),
                [],
            )
        except SchemaChangeRefusedError as exc:
            if len(drifted) > 1:
                redeployed: List[str] = []
                refused: List[SchemaRefusal] = []
                for base in drifted:
                    names, refusals = self._redeploy_drifted(tenant_id, [base])
                    redeployed.extend(names)
                    refused.extend(refusals)
                return redeployed, refused
            return [], [self._record_refusal(tenant_id, drifted[0], shipped, exc)]
        except SchemaRevisionConflictError as exc:
            if exc.peer_revision != "tombstone" or exc.activated:
                raise
            logger.info(
                f"'{exc.schema_name}' was deleted by another process before its "
                f"redeploy activated; skipped"
            )
            left = [
                base
                for base in drifted
                if self._full_name(tenant_id, base) != exc.schema_name
            ]
            return self._redeploy_drifted(tenant_id, left) if left else ([], [])

    def _record_refusal(
        self,
        tenant_id: str,
        base_schema_name: str,
        shipped: Dict[str, str],
        exc: SchemaChangeRefusedError,
    ) -> SchemaRefusal:
        refusal = SchemaRefusal(
            tenant_id=canonical_tenant_id(tenant_id),
            base_schema_name=base_schema_name,
            schema_name=self._full_name(tenant_id, base_schema_name),
            error=str(exc),
            refused_at=datetime.now(timezone.utc).isoformat(),
        )
        logger.warning(
            f"Redeploy of '{refusal.schema_name}' for tenant '{refusal.tenant_id}' "
            f"was refused and is left as it is: {exc}"
        )
        try:
            self._config_manager.store.set_config(
                tenant_id=SYSTEM_TENANT_ID,
                scope=ConfigScope.SCHEMA,
                service=SCHEMA_REFUSALS_SERVICE,
                config_key=refusal.schema_name,
                config_value={
                    **asdict(refusal),
                    "definition_sha256": _definition_digest(shipped[base_schema_name]),
                },
            )
        except Exception as store_exc:
            raise RegistryStorageError(
                f"Cannot record the refused redeploy of {refusal.schema_name!r}: "
                f"{type(store_exc).__name__}: {store_exc}"
            ) from store_exc
        return refusal

    def deploy_schema(
        self,
        tenant_id: str,
        base_schema_name: str,
        config: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> str:
        """Deploy and register one tenant schema through the batch path."""
        return self.deploy_schemas(tenant_id, [base_schema_name], config, force)[0]

    def deploy_schemas(
        self,
        tenant_id: str,
        base_schema_names: List[str],
        config: Optional[Dict[str, Any]] = None,
        force: bool = False,
        require_registered: bool = False,
    ) -> List[str]:
        """Journal every new schema, activate once, then register the batch.

        Returns full names in request order, including already registered names.
        With ``require_registered`` a schema whose stored row is absent or a
        tombstone when read under the deploy lock is skipped and left out of
        the result; a tombstone landing later is refused by the revision fence.
        A registered schema whose stored definition differs from the one the
        schema loader supplies is redeployed with the loaded definition; its
        registration keeps the stored ``config`` unless one is passed.
        All intents stay pending until every registration succeeds. The backend
        owns package reconstruction and the single convergence wait. The batch
        registers under the backend's deployment lease and is refused with
        :class:`TenantDeletedError` once the tenant is marked deleted; its
        intents then stay for the tenant's delete to remove.
        """
        from collections import Counter

        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        self._validate_tenant_id(tenant_id)
        if not base_schema_names:
            raise ValueError("base_schema_names is required")
        for base in base_schema_names:
            self._validate_schema_name(base)
        duplicates = sorted(
            base for base, count in Counter(base_schema_names).items() if count != 1
        )
        if duplicates:
            raise ValueError(f"Duplicate base schema names: {duplicates}")
        tenant_id = canonical_tenant_id(tenant_id)
        # A deleted tenant's schemas are never deployed again until the tenant
        # is created again; re-checked under the deploy lease before activation.
        raise_if_tenant_deleted(self._config_manager.store, tenant_id)
        names = [f"{base}_{tenant_id.replace(':', '_')}" for base in base_schema_names]

        def load_definition(base, name):
            try:
                definition = self._schema_loader.load_schema(base)
            except Exception as exc:
                raise SchemaLoadError(
                    f"Failed to load base schema '{base}': {exc}"
                ) from exc
            definition["name"] = name
            return json.dumps(definition)

        definitions = {
            base: load_definition(base, name)
            for base, name in zip(base_schema_names, names)
        }

        def needs_deploy(base, name, info):
            if info is None or info.full_schema_name != name:
                return True
            if _same_definition(info.schema_definition, definitions[base]):
                return False
            logger.info(
                f"Registered schema '{name}' differs from the shipped "
                f"'{base}' definition; redeploying it"
            )
            return True

        with SchemaRegistry._deploy_lock:
            # The stored row per schema, not this registry's memory of it: a
            # peer may have redeployed under a definition this process last saw
            # an older version of, and a deploy decided from the stale copy
            # activates a package the store already holds.
            skipped = {
                base
                for base in base_schema_names
                if require_registered and self._stored_schema(tenant_id, base) is None
            }
            requested = [
                (base, name)
                for base, name in zip(base_schema_names, names)
                if base not in skipped
                and needs_deploy(
                    base, name, None if force else self._stored_schema(tenant_id, base)
                )
            ]

            def result():
                return [
                    name
                    for base, name in zip(base_schema_names, names)
                    if base not in skipped
                ]

            if not requested:
                return result()
            # Every tenant's schema, read only once there is something to
            # deploy: it is the deployment package's other half. Ensuring an
            # already-deployed schema — memory init does it per tenant on a
            # serving request — never reaches this.
            existing_schemas = self._get_all_schemas()
            # A peer deletion or redefinition landing between the decision
            # above and this refresh must not leave the package without a
            # schema this call was asked to ensure.
            refreshed = {
                (info.tenant_id, info.base_schema_name): info
                for info in existing_schemas
            }
            requested = [
                (base, name)
                for base, name in zip(base_schema_names, names)
                if base not in skipped
                and (
                    (base, name) in requested
                    or needs_deploy(
                        base, name, None if force else refreshed.get((tenant_id, base))
                    )
                )
            ]
            previous_schemas = [
                {
                    "name": info.full_schema_name,
                    "definition": info.schema_definition,
                    "tenant_id": info.tenant_id,
                    "base_schema_name": info.base_schema_name,
                }
                for info in existing_schemas
            ]
            registrations = []
            intents = {}
            # The registry revision each requested schema's deploy was decided
            # from. The backend re-checks it under the deploy lease before
            # activating, and an existing schema's re-registration is
            # conditional on it, so a peer's tombstone or registration landing
            # at any point after this read is never overwritten.
            decided_versions: Dict[str, int] = {}
            for base, name in requested:
                for existing in existing_schemas:
                    if existing.full_schema_name == name and (
                        existing.tenant_id,
                        existing.base_schema_name,
                    ) != (tenant_id, base):
                        raise RegistryStorageError(
                            f"Schema name {name!r} belongs to another tenant"
                        )
                registration = {
                    "tenant_id": tenant_id,
                    "base_schema_name": base,
                    "full_schema_name": name,
                    "schema_definition": definitions[base],
                    "config": config or {},
                    "deployment_time": datetime.now(timezone.utc).isoformat(),
                }
                stored = self._config_manager.store.get_config(
                    tenant_id=tenant_id,
                    scope=ConfigScope.SCHEMA,
                    service=SCHEMA_REGISTRY_SERVICE,
                    config_key=f"schema_{base}",
                )
                if stored is None or stored.config_value.get("deleted", False):
                    if require_registered:
                        skipped.add(base)
                        continue
                    intent = self._deployment_intents.prepare(
                        registration,
                        grace_s=_SCHEMA_INTENT_GRACE_S,
                        registry_version=0 if stored is None else stored.version,
                    )
                    intents[name] = intent
                    registration = intent["registration"]
                else:
                    decided_versions[name] = stored.version
                    if config is None:
                        registration["config"] = stored.config_value.get("config", {})
                registrations.append(registration)
            if not registrations:
                return result()

            replacing = {row["full_schema_name"] for row in registrations}
            # Carried schemas are this snapshot's view of every other schema;
            # a backend that rebuilds them from the registry under its deploy
            # lease drops the ones a peer deleted since.
            all_schemas = [
                {**schema, "carried": True}
                for schema in previous_schemas
                if schema["name"] not in replacing
            ]
            all_schemas.extend(
                {
                    "name": row["full_schema_name"],
                    "definition": row["schema_definition"],
                    "tenant_id": tenant_id,
                    "base_schema_name": row["base_schema_name"],
                    "registry_version": (
                        intents[row["full_schema_name"]]["registry_version"]
                        if row["full_schema_name"] in intents
                        else decided_versions[row["full_schema_name"]]
                    ),
                }
                for row in registrations
            )
            subject = (
                f"schema '{names[0]}'"
                if len(names) == 1
                else f"tenant '{tenant_id}' schemas {base_schema_names}"
            )
            try:
                if not self._backend.deploy_schemas(all_schemas):
                    raise BackendDeploymentError(f"Backend failed to deploy {subject}")
            except Exception as exc:
                activated = isinstance(exc, SchemaConvergenceError)
                if isinstance(
                    exc,
                    (SchemaRevisionConflictError, LeaseWaitTimeout, TenantDeletedError),
                ):
                    deployment_error = exc
                else:
                    error_type = (
                        SchemaChangeRefusedError
                        if isinstance(exc, SchemaChangeRefusedError)
                        else BackendDeploymentError
                    )
                    deployment_error = error_type(
                        f"Backend deployment failed for {subject}: {exc}. "
                        + (
                            "The schema is live; its registration completes by recovery."
                            if activated and intents
                            else "The durable definition is retained for late activation."
                        )
                    )
                if not activated:
                    for intent in intents.values():
                        try:
                            self._deployment_intents.retire(intent)
                        except Exception as retirement_exc:
                            detail = f"Intent retirement failed: {retirement_exc}. The durable record is retained for recovery."
                            deployment_error.add_note(detail)
                            logger.error(detail)
                if deployment_error is exc:
                    raise
                raise deployment_error from exc

            # Registration runs under the deployment lease a tenant delete reads
            # the registry and drops the schemas under, after the delete's
            # marker is re-checked: it lands before the delete reads, or is
            # refused and the delete drops the live, unregistered schema.
            with self._backend.deployment_lease():
                raise_if_tenant_deleted(self._config_manager.store, tenant_id)
                for registration in registrations:
                    self._register_deployed(
                        registration,
                        intents,
                        decided_versions,
                        previous_schemas,
                        tenant_id,
                    )
                for intent in intents.values():
                    self._deployment_intents.complete(intent)
        return result()

    def _register_deployed(
        self,
        registration: Dict[str, Any],
        intents: Dict[str, Dict[str, Any]],
        decided_versions: Dict[str, int],
        previous_schemas: List[Dict[str, Any]],
        tenant_id: str,
    ) -> None:
        """Register one schema ``deploy_schemas`` activated, conditional on
        the revision its deploy was decided from."""
        name = registration["full_schema_name"]
        intent = intents.get(name)
        try:
            if intent:
                self.register_schema(
                    **registration, expected_version=intent["registry_version"]
                )
            else:
                self.register_schema(
                    **registration, expected_version=decided_versions[name]
                )
        except Exception as exc:
            if intents:
                detail = (
                    "Durable registration recovery is pending; the schema is preserved."
                )
            elif isinstance(exc, RegistryConflictError):
                try:
                    peer_revision = self._peer_revision(
                        tenant_id, registration["base_schema_name"]
                    )
                except Exception as read_exc:
                    raise SchemaRevisionConflictError(
                        name, "unknown", activated=True
                    ) from read_exc
                raise SchemaRevisionConflictError(
                    name, peer_revision, activated=True
                ) from exc
            else:
                self._rollback_deployment(previous_schemas, name)
                detail = "Existing-schema deployment rollback was requested."
            raise RegistryStorageError(
                f"Failed to register schema '{name}' in ConfigStore: {exc}. {detail}"
            ) from exc

    def _peer_revision(self, tenant_id: str, base_schema_name: str) -> str:
        """``"tombstone"`` when the stored row is a deletion, else
        ``"registration"``."""

        stored = self._config_manager.store.get_config(
            tenant_id=canonical_tenant_id(tenant_id),
            scope=ConfigScope.SCHEMA,
            service=SCHEMA_REGISTRY_SERVICE,
            config_key=f"schema_{base_schema_name}",
        )
        if stored is None or stored.config_value.get("deleted", False):
            return "tombstone"
        return "registration"

    def confirm_decided_revisions(
        self, schema_definitions: List[Dict[str, Any]]
    ) -> None:
        """Refuse a deploy whose requested schemas' registry rows moved.

        Called by a backend under its deploy lease, before it activates: each
        definition carrying the ``registry_version`` its deploy was decided
        from must still find that revision stored. A peer's tombstone or
        registration since is authoritative, so the deploy raises
        :class:`SchemaRevisionConflictError` instead of activating over it.
        A requested schema of a tenant marked deleted raises
        :class:`TenantDeletedError`: a tenant delete marks the tenant before it
        takes this lease to drop the schemas, so a deploy reaching activation
        after the mark never recreates them.
        """

        requested_tenants = sorted(
            {
                canonical_tenant_id(definition["tenant_id"])
                for definition in schema_definitions
                if "registry_version" in definition
            }
        )
        for tenant_id in requested_tenants:
            raise_if_tenant_deleted(self._config_manager.store, tenant_id)
        for definition in schema_definitions:
            if "registry_version" not in definition:
                continue
            stored = self._config_manager.store.get_config(
                tenant_id=canonical_tenant_id(definition["tenant_id"]),
                scope=ConfigScope.SCHEMA,
                service=SCHEMA_REGISTRY_SERVICE,
                config_key=f"schema_{definition['base_schema_name']}",
            )
            current = 0 if stored is None else stored.version
            if current != definition["registry_version"]:
                raise SchemaRevisionConflictError(
                    definition["name"],
                    "tombstone"
                    if stored is not None and stored.config_value.get("deleted", False)
                    else "registration",
                    activated=False,
                )

    def reconcile_deployment_intents(
        self, live_names: set[str], fence: Optional[Callable[[], None]] = None
    ) -> List[SchemaInfo]:
        """Complete due intents for schemas confirmed live by the config server.

        Recovery writes the owner's exact registry payload and never deletes or
        deploys schemas. Fresh intents wait 90 seconds for normal registration.
        ``fence`` runs before each write it makes (see
        ``SchemaDeploymentIntents.reconcile``).
        """
        from dataclasses import asdict

        self._load_schemas_from_storage()
        registered = {
            info.full_schema_name: asdict(info) for info in self._schemas.values()
        }
        recovered = self._deployment_intents.reconcile(
            live_names,
            registered,
            lambda row, version: self.register_schema(**row, expected_version=version),
            fence=fence,
        )
        return [SchemaInfo(**row) for row in recovered]

    def deployment_lease(self, **kwargs) -> SchemaDeployLease:
        """An unacquired lease over the whole Vespa application package.

        Serialises package replacement across processes and pods; see
        ``SchemaDeployLease``.
        """
        return SchemaDeployLease(self._config_manager.store, **kwargs)

    def reserved_schemas(self, live_names: set[str]) -> Dict[str, Dict[str, Any]]:
        """Full schema names owned by an activation in flight, with their
        exact registration payloads (see ``SchemaDeploymentIntents.reserved``).

        Any process rebuilding the application package must keep these as
        survivors: they are registrations in progress in another process,
        not orphans, and their registry record does not exist yet.
        """
        return self._deployment_intents.reserved(live_names)

    def get_tenant_schemas(
        self, tenant_id: str, strict: bool = False
    ) -> List[SchemaInfo]:
        """
        Get all schemas deployed for a specific tenant.

        This is the critical method that prevents schema wipeout.
        Before deploying a new schema, call this to get ALL existing schemas
        and include them in the deployment.

        Args:
            tenant_id: Tenant identifier
            strict: Raise when the refresh fails instead of answering from
                the in-memory cache.

        Returns:
            List of SchemaInfo objects for all deployed schemas

        Example:
            # Get all existing schemas before deploying new one
            existing_schemas = registry.get_tenant_schemas("test_tenant")

            # Create ApplicationPackage with ALL schemas
            app_package = ApplicationPackage("cogniverse")

            # Add the new schema
            app_package.add_schema(new_schema)

            # Add ALL existing schemas from registry
            for schema_info in existing_schemas:
                existing_schema = reconstruct_schema(schema_info.schema_definition)
                app_package.add_schema(existing_schema)

            # Now deployment won't wipe existing schemas
            deploy_package(app_package)
        """
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        tenant_id = canonical_tenant_id(tenant_id)
        try:
            self._load_schemas_from_storage()
        except Exception as exc:
            if strict:
                raise
            logger.warning(
                f"get_tenant_schemas: refresh from storage failed, "
                f"falling back to in-memory cache: {exc}"
            )
        return [
            schema_info
            for (tid, _), schema_info in self._schemas.items()
            if tid == tenant_id
        ]

    def _get_all_schemas(self, strict: bool = False) -> List[SchemaInfo]:
        """
        Get all deployed schemas across all tenants (PRIVATE - internal use only).

        Used internally by deploy_schema() to collect existing schemas before deployment.
        This method provides cross-tenant schema access for backends that require
        all schemas to be redeployed together.

        Reloads from persistent storage on every call so peer SchemaRegistry
        instances (e.g., the graph backend's registry vs. the ingestion
        backend's registry) see schemas registered by the other since their
        last refresh. Without this, the docs-then-graph flow races: ingestion
        registers ``document_text_<tenant>`` in DB, graph deploy reads its
        own stale in-memory dict, the deploy package omits document_text,
        and Vespa rejects the deploy as "schema removal".

        Args:
            strict: Raise when the refresh fails instead of answering from
                the in-memory cache.

        Returns:
            List of all SchemaInfo objects across all tenants

        Note:
            This is a private method. External code should NOT call this directly.
            Use deploy_schema() for orchestrated deployment instead.
        """
        try:
            self._load_schemas_from_storage()
        except Exception as exc:
            if strict:
                raise
            logger.warning(
                f"_get_all_schemas: refresh from storage failed, "
                f"falling back to in-memory cache: {exc}"
            )
        return list(self._schemas.values())

    def schema_exists(self, tenant_id: str, base_schema_name: str) -> bool:
        """
        Check if schema already deployed for tenant.

        Reads this tenant's row for the schema from persistent storage on
        every call, never from what this registry holds: another process (a
        runtime worker or replica, the CLI, a migration job) may have dropped
        or registered the schema since, and a deploy decided from a stale
        "deployed" would never deploy it. A storage outage raises. Use this
        before deploying to avoid unnecessary redeployments.

        Args:
            tenant_id: Tenant identifier
            base_schema_name: Original schema name

        Returns:
            True if schema is deployed and not deleted, False otherwise

        Example:
            if not registry.schema_exists("test_tenant", "video_colpali_smol500_mv_frame"):
                # Deploy schema
                deploy_schema(...)
                # Register after successful deployment
                registry.register_schema(...)
        """
        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        tenant_id = canonical_tenant_id(tenant_id)
        return self._stored_schema(tenant_id, base_schema_name) is not None

    def _stored_schema(
        self, tenant_id: str, base_schema_name: str
    ) -> Optional[SchemaInfo]:
        """This tenant's stored row for the schema, or None when it has none.

        Reads that one row rather than rebuilding the registry: the rebuild
        visits and parses every tenant's schema definition, and callers on the
        serving path ask this per request. The row read replaces whatever this
        registry held, so a definition a peer changed is seen here. A storage
        outage raises (strict mode) — an outage must never read as "not
        deployed".
        """

        tenant_id = canonical_tenant_id(tenant_id)
        try:
            stored = self._config_manager.store.get_config(
                tenant_id=tenant_id,
                scope=ConfigScope.SCHEMA,
                service=SCHEMA_REGISTRY_SERVICE,
                config_key=f"schema_{base_schema_name}",
            )
        except Exception as exc:
            message = (
                f"Cannot tell whether {base_schema_name!r} is deployed for tenant "
                f"{tenant_id!r}: failed to read schema storage: "
                f"{type(exc).__name__}: {exc}"
            )
            logger.error(message)
            raise SchemaRegistryInitializationError(message) from exc
        key = (tenant_id, base_schema_name)
        if stored is None or stored.config_value.get("deleted", False):
            self._schemas.pop(key, None)
            return None
        info = _schema_info(stored.config_value)
        self._schemas[key] = info
        return info

    def unregister_schema(self, tenant_id: str, base_schema_name: str) -> None:
        """
        Remove schema from registry (when deleted from backend).

        Marks schema as deleted in persistent storage and removes from in-memory registry.
        This preserves audit trail in persistent storage.

        Args:
            tenant_id: Tenant identifier
            base_schema_name: Original schema name

        Example:
            # After deleting schema from Vespa
            delete_schema_from_vespa(...)
            # Unregister from registry
            registry.unregister_schema("test_tenant", "video_colpali_smol500_mv_frame")
        """

        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        # Canonicalize so register/deploy/exists/unregister all converge
        # on the same storage key.
        tenant_id = canonical_tenant_id(tenant_id)

        logger.info(
            f"Unregistering schema '{base_schema_name}' for tenant '{tenant_id}'"
        )

        # Mark schema as deleted in persistent storage (preserves audit trail)
        config_key = f"schema_{base_schema_name}"

        # Get existing entry to mark as deleted
        entry = self._config_manager.store.get_config(
            tenant_id=tenant_id,
            scope=ConfigScope.SCHEMA,
            service=SCHEMA_REGISTRY_SERVICE,
            config_key=config_key,
        )

        schema_info = (
            dict(entry.config_value)
            if entry
            else {
                "tenant_id": tenant_id,
                "base_schema_name": base_schema_name,
                "full_schema_name": f"{base_schema_name}_{tenant_id.replace(':', '_')}",
            }
        )
        schema_info["deleted"] = True
        schema_info["deleted_at"] = datetime.now(timezone.utc).isoformat()
        try:
            self._config_manager.store.set_config(
                tenant_id=tenant_id,
                scope=ConfigScope.SCHEMA,
                service=SCHEMA_REGISTRY_SERVICE,
                config_key=config_key,
                config_value=schema_info,
            )
        finally:
            invalidate_deployed_schema_names(tenant_id)

        # Remove from in-memory registry
        key = (tenant_id, base_schema_name)
        if key in self._schemas:
            del self._schemas[key]

    def unregister_tenant_schemas(self, tenant_id: str) -> None:
        """
        Remove all schemas for a tenant.

        Call this when deleting a tenant to clean up their schemas.

        Args:
            tenant_id: Tenant identifier

        Example:
            # When deleting a tenant
            delete_tenant_from_vespa(...)
            registry.unregister_tenant_schemas("test_tenant")
        """
        logger.info(f"Unregistering all schemas for tenant '{tenant_id}'")
        schemas = self.get_tenant_schemas(tenant_id)
        for schema in schemas:
            self.unregister_schema(tenant_id, schema.base_schema_name)
