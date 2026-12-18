"""
Vespa-backed storage for adapter registry.

Stores trained adapter metadata in Vespa for multi-tenant management.
"""

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from vespa.application import Vespa

from cogniverse_sdk.interfaces.adapter_store import AdapterStore
from cogniverse_vespa._vespa_factory import (
    hit_fields,
    make_persistent_vespa_ops,
    raise_if_degraded,
)
from cogniverse_vespa._yql import yql_quote

logger = logging.getLogger(__name__)

_STATS_MAX_ADAPTERS = 1000
_ACTIVE_SET_LIMIT = 400
# Every reader of a tenant's active adapters agrees on which one is newest.
_NEWEST_ACTIVATION_FIRST = "order by activated_at_ns desc, adapter_id desc"


class VespaAdapterStore(AdapterStore):
    """
    Vespa-backed storage for adapter metadata.

    Stores adapter metadata as Vespa documents in the adapter_registry schema.
    Provides CRUD operations and activation management for adapters.

    Schema: adapter_registry
    Document structure:
    {
        "fields": {
            "adapter_id": "uuid-string",
            "tenant_id": "tenant1",
            "name": "routing_sft_v1",
            "version": "1.0.0",
            "base_model": "HuggingFaceTB/SmolLM-135M",
            "model_type": "llm",
            "agent_type": "routing",
            "training_method": "sft",
            "adapter_path": "/path/to/adapter",
            "status": "active",
            "is_active": 1,
            "activated_at_ns": 1704067200000000000,
            "metrics": "{}",
            "training_config": "{}",
            "experiment_run_id": "run_xxx",
            "created_at": "2024-01-01T00:00:00",
            "updated_at": "2024-01-01T00:00:00"
        }
    }
    """

    def __init__(
        self,
        vespa_app: Optional[Vespa] = None,
        backend_url: str = "http://localhost",
        backend_port: int = 8080,
        schema_name: str = "adapter_registry",
    ):
        """
        Initialize Vespa adapter store.

        Args:
            vespa_app: Existing Vespa application instance (optional)
            backend_url: Backend server URL
            backend_port: Backend server port
            schema_name: Vespa schema name for adapter storage
        """
        if vespa_app is not None:
            self.vespa_app = vespa_app
        else:
            # Persistent session: set_active alone issues several sequential
            # reads/writes — per-op VespaSync handshakes multiplied them.
            self.vespa_app = make_persistent_vespa_ops(
                url=backend_url, port=backend_port
            )

        self.schema_name = schema_name
        logger.info(
            f"VespaAdapterStore initialized with schema: {schema_name} "
            f"at {backend_url}:{backend_port}"
        )

    def close(self) -> None:
        """Release the persistent HTTP session (no-op for injected apps)."""
        close = getattr(self.vespa_app, "close", None)
        if callable(close):
            close()

    def initialize(self) -> None:
        """
        Initialize the adapter store.

        For Vespa, this assumes the schema already exists.
        Schema must be deployed separately via vespa-cli or application package.
        """
        try:
            self.vespa_app.query(
                yql=f"select * from {self.schema_name} where true limit 1"
            )
            logger.info(f"Vespa schema '{self.schema_name}' is accessible")
        except Exception as e:
            logger.warning(
                f"Could not verify Vespa schema '{self.schema_name}': {e}. "
                "Ensure schema is deployed before using VespaAdapterStore."
            )

    def save_adapter(self, metadata: Dict[str, Any]) -> str:
        """
        Save adapter metadata to Vespa.

        Args:
            metadata: Adapter metadata dict (from AdapterMetadata.to_vespa_doc())

        Returns:
            adapter_id of the saved adapter

        Raises:
            ValueError: If adapter_id is missing
            Exception: If Vespa operation fails
        """
        adapter_id = metadata.get("adapter_id")
        if not adapter_id:
            raise ValueError("adapter_id is required in metadata")

        # Create document ID
        doc_id = f"{self.schema_name}::{adapter_id}"

        # Feed document to Vespa
        try:
            self.vespa_app.feed_data_point(
                schema=self.schema_name,
                data_id=doc_id,
                fields=metadata,
            )
            logger.info(f"Saved adapter {adapter_id} to Vespa")
            return adapter_id

        except Exception as e:
            logger.error(f"Failed to save adapter to Vespa: {e}")
            raise

    def get_adapter(self, adapter_id: str) -> Optional[Dict[str, Any]]:
        """
        Get adapter metadata by ID.

        Args:
            adapter_id: Unique adapter identifier

        Returns:
            Adapter metadata dict or None if not found
        """
        yql = f"select * from {self.schema_name} where adapter_id contains {yql_quote(adapter_id)} limit 1"

        try:
            response = self.vespa_app.query(yql=yql)
            # A soft-timeout is HTTP 200 with empty hits — reading it as
            # "no adapter" masks the degradation.
            raise_if_degraded(response, f"adapter {adapter_id}")

            if not response.hits or len(response.hits) == 0:
                return None

            return {
                "fields": hit_fields(
                    response.hits[0], ("adapter_id",), f"adapter {adapter_id}"
                )
            }

        except Exception as e:
            # Absent adapter already returned None above; a failure here is a
            # backend error, not "no adapter" — raise so it isn't masked.
            logger.error(f"Failed to retrieve adapter from Vespa: {e!r}")
            raise

    def list_adapters(
        self,
        tenant_id: str,
        agent_type: Optional[str] = None,
        status: Optional[str] = None,
        model_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        List adapters matching criteria.

        Args:
            tenant_id: Tenant identifier
            agent_type: Filter by agent type (None = all)
            status: Filter by status (None = all)
            model_type: Filter by model type (None = all)
            limit: Maximum number of results

        Returns:
            List of adapter metadata dicts
        """
        conditions = [f"tenant_id contains {yql_quote(tenant_id)}"]

        if agent_type:
            conditions.append(f"agent_type contains {yql_quote(agent_type)}")

        if status:
            conditions.append(f"status contains {yql_quote(status)}")

        if model_type:
            conditions.append(f"model_type contains {yql_quote(model_type)}")

        where_clause = " and ".join(conditions)
        yql = f"select * from {self.schema_name} where {where_clause} limit {limit}"

        try:
            response = self.vespa_app.query(yql=yql)
            raise_if_degraded(response, f"adapters for tenant {tenant_id}")

            results = []
            for hit in response.hits:
                results.append(
                    {
                        "fields": hit_fields(
                            hit, ("adapter_id",), f"adapters for tenant {tenant_id}"
                        )
                    }
                )

            return results

        except Exception as e:
            # A backend read FAILURE must not read as "no adapters" — that
            # silently reverts a tenant's finetuned LoRA to the base model.
            # Raise, matching get_adapter/get_active_adapter.
            logger.error(f"Failed to list adapters from Vespa: {e!r}")
            raise

    def get_active_adapter(
        self, tenant_id: str, agent_type: str
    ) -> Optional[Dict[str, Any]]:
        """
        Get the active adapter for a tenant and agent type: the most recently
        activated one, should a concurrent activation have left two flagged.

        Args:
            tenant_id: Tenant identifier
            agent_type: Agent type

        Returns:
            Active adapter metadata or None if no active adapter
        """
        try:
            active = self._active_adapters(tenant_id, agent_type, limit=1)
        except Exception as e:
            # A failure here is a backend error — raise rather than masking
            # it as "none active", which reverts the tenant to the base model.
            logger.error(f"Failed to get active adapter from Vespa: {e!r}")
            raise
        return {"fields": active[0]} if active else None

    def _active_adapters(
        self, tenant_id: str, agent_type: str, limit: int
    ) -> List[Dict[str, Any]]:
        """The tenant's adapters flagged active, newest activation first."""
        context = f"active adapter for {tenant_id}/{agent_type}"
        yql = (
            f"select * from {self.schema_name} "
            f"where tenant_id contains {yql_quote(tenant_id)} "
            f"and agent_type contains {yql_quote(agent_type)} "
            f"and is_active = 1 "
            f"{_NEWEST_ACTIVATION_FIRST} "
            f"limit {limit}"
        )
        response = self.vespa_app.query(yql=yql)
        # Degraded 200 + empty hits read as "no active adapter" silently
        # reverts the tenant's finetuned LoRA to the base model — raise.
        raise_if_degraded(response, context)
        return [hit_fields(hit, ("adapter_id",), context) for hit in response.hits]

    def set_active(self, adapter_id: str, tenant_id: str, agent_type: str) -> None:
        """
        Set an adapter as active for a tenant and agent type.

        Deactivates any previously active adapter for the same tenant+agent_type.
        When activations race, the most recent one stays active.

        Args:
            adapter_id: Adapter to activate
            tenant_id: Tenant identifier
            agent_type: Agent type

        Raises:
            ValueError: If adapter not found
            RuntimeError: If a previously active adapter could not be
                deactivated; the new one is active and served
            Exception: If Vespa operation fails
        """
        target = self.get_adapter(adapter_id)
        if target is None:
            raise ValueError(f"Adapter not found: {adapter_id}")
        target_fields = target["fields"]
        target_tenant = target_fields.get("tenant_id")
        target_agent_type = target_fields.get("agent_type")
        if target_tenant != tenant_id or target_agent_type != agent_type:
            raise ValueError(
                f"{adapter_id} belongs to {target_tenant}/{target_agent_type}, "
                f"not {tenant_id}/{agent_type}"
            )

        # Activate first, then deactivate every other active adapter but the
        # newest. Concurrent activations each run the sweep after their own
        # write and keep the same newest adapter, so exactly one stays active,
        # and a failed write never leaves the tenant with none.
        self._update_adapter_fields(
            adapter_id,
            {"is_active": 1, "status": "active", "activated_at_ns": time.time_ns()},
            current=target,
        )
        active = [
            fields["adapter_id"]
            for fields in self._active_adapters(
                tenant_id, agent_type, limit=_ACTIVE_SET_LIMIT
            )
        ]
        for stale_id in active[1:]:
            try:
                self._update_adapter_fields(
                    stale_id, {"is_active": 0, "status": "inactive"}
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Activated {adapter_id} for {tenant_id}/{agent_type} but "
                    f"could not deactivate {stale_id}"
                ) from exc
            logger.info(f"Deactivated adapter {stale_id}")
        if active and active[0] != adapter_id:
            logger.info(
                f"Activation of {adapter_id} for {tenant_id}/{agent_type} was "
                f"superseded by {active[0]}"
            )
        else:
            logger.info(f"Activated adapter {adapter_id} for {tenant_id}/{agent_type}")

    def deactivate_adapter(self, adapter_id: str) -> None:
        """
        Deactivate an adapter.

        Args:
            adapter_id: Adapter to deactivate
        """
        self._update_adapter_fields(adapter_id, {"is_active": 0, "status": "inactive"})
        logger.info(f"Deactivated adapter {adapter_id}")

    def deprecate_adapter(self, adapter_id: str) -> None:
        """
        Deprecate an adapter.

        Marks adapter as deprecated and deactivates it.

        Args:
            adapter_id: Adapter to deprecate
        """
        self._update_adapter_fields(
            adapter_id, {"is_active": 0, "status": "deprecated"}
        )
        logger.info(f"Deprecated adapter {adapter_id}")

    def delete_adapter(self, adapter_id: str) -> bool:
        """
        Delete an adapter from the registry.

        Args:
            adapter_id: Adapter to delete

        Returns:
            True if deleted, False if not found
        """
        doc_id = f"{self.schema_name}::{adapter_id}"

        try:
            response = self.vespa_app.delete_data(
                schema=self.schema_name, data_id=doc_id
            )
            status = getattr(response, "status_code", None)
            if status == 404:
                return False
            if status != 200:
                raise RuntimeError(
                    f"Vespa returned HTTP {status} deleting adapter {adapter_id}"
                )
            logger.info(f"Deleted adapter {adapter_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete adapter {adapter_id}: {e}")
            raise

    def _update_adapter_fields(
        self,
        adapter_id: str,
        updates: Dict[str, Any],
        *,
        current: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Update several fields on an adapter in ONE read + ONE write.

        set_active/deactivate/deprecate change ``is_active`` AND ``status``
        together; updating them field-by-field re-read and re-wrote the whole
        document once per field (4 reads + 4 writes for a single set_active).

        Raises:
            ValueError: If adapter not found
        """
        # Get current adapter
        adapter = current if current is not None else self.get_adapter(adapter_id)
        if not adapter:
            raise ValueError(f"Adapter not found: {adapter_id}")

        # Apply the updates, then filter Vespa system fields — filtering
        # first let a system field smuggled in via ``updates`` reach the feed.
        system_fields = {"sddocname", "documentid", "relevance"}
        fields = dict(adapter["fields"])
        fields.update(updates)
        fields = {k: v for k, v in fields.items() if k not in system_fields}
        fields["updated_at"] = datetime.now(timezone.utc).isoformat()

        # Save back
        doc_id = f"{self.schema_name}::{adapter_id}"
        self.vespa_app.feed_data_point(
            schema=self.schema_name,
            data_id=doc_id,
            fields=fields,
        )

    def _update_adapter_field(
        self, adapter_id: str, field_name: str, field_value: Any
    ) -> None:
        """Update a single field on an adapter (delegates to the batched path)."""
        self._update_adapter_fields(adapter_id, {field_name: field_value})

    def health_check(self) -> bool:
        """
        Check if storage backend is healthy.

        Returns:
            True if healthy, False otherwise
        """
        try:
            self.vespa_app.query(
                yql=f"select * from {self.schema_name} where true limit 1"
            )
            return True
        except Exception as e:
            logger.error(f"Vespa health check failed: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """
        Get storage statistics.

        Returns:
            Dictionary with storage statistics
        """
        yql = (
            f"select adapter_id, tenant_id, status from {self.schema_name} "
            f"where true limit {_STATS_MAX_ADAPTERS}"
        )
        try:
            # The default query profile caps hits at 400.
            response = self.vespa_app.query(
                body={
                    "yql": yql,
                    "hits": _STATS_MAX_ADAPTERS,
                    "maxHits": _STATS_MAX_ADAPTERS,
                }
            )
            raise_if_degraded(response, "adapter stats")

            rows = [
                hit_fields(hit, ("tenant_id",), "adapter stats")
                for hit in response.hits
            ]
            matched = response.get_json()["root"]["fields"]["totalCount"]
            if matched != len(rows):
                raise RuntimeError(
                    f"Adapter stats read {len(rows)} of {matched} adapters"
                )
            total_adapters = len(rows)
            unique_tenants = len(set(fields["tenant_id"] for fields in rows))

            # Count by status
            status_counts: Dict[str, int] = {}
            for fields in rows:
                status = fields.get("status", "unknown")
                status_counts[status] = status_counts.get(status, 0) + 1

            return {
                "total_adapters": total_adapters,
                "total_tenants": unique_tenants,
                "adapters_by_status": status_counts,
                "storage_backend": "vespa",
                "schema_name": self.schema_name,
            }

        except Exception as e:
            # Zero-counts on an outage read as "no adapters registered" —
            # raise, matching every other read in this store.
            logger.error(f"Failed to get stats from Vespa: {e!r}")
            raise
