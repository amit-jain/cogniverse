"""Tenant utilities for handling org:tenant identifiers and storage paths.

Re-exports the tenant identity helpers of
``cogniverse_foundation.common.tenant_utils`` and holds the tenant deletion
markers, which every process reads before deploying a tenant schema or
writing a tenant's memory.
"""

from cogniverse_foundation.common.tenant_utils import (
    SYSTEM_TENANT_ID,
    TEST_TENANT_ID,
    canonical_tenant_id,
    get_tenant_storage_path,
    parse_tenant_id,
    require_tenant_id,
    sanitize_k8s_label_value,
    validate_tenant_id,
)

__all__ = [
    "SYSTEM_TENANT_ID",
    "TEST_TENANT_ID",
    "parse_tenant_id",
    "canonical_tenant_id",
    "get_tenant_storage_path",
    "validate_tenant_id",
    "require_tenant_id",
    "sanitize_k8s_label_value",
    "TenantDeletedError",
    "mark_tenant_deleted",
    "complete_tenant_delete",
    "clear_tenant_deleted",
    "tenant_is_deleted",
    "tenant_delete_pending",
    "raise_if_tenant_deleted",
]


# A deleted tenant is marked in the config store before any of its schemas are
# dropped, and the marker is read (a point read of one document) before every
# tenant schema deploy and every memory write, so no process can recreate the
# tenant's state after the delete began, whatever it still holds in memory.
TENANT_DELETIONS_SERVICE = "tenant_deletions"
_DELETED = {"deleted": True}
# A delete records here that it began, before it marks the tenant, and removes
# the record once every step of it has completed: a marker without this record
# is a completed delete.
PENDING_TENANT_DELETIONS_SERVICE = "tenant_deletions_pending"
_PENDING = {"pending": True}


class TenantDeletedError(RuntimeError):
    """A write or schema deploy for a tenant that has been deleted."""

    def __init__(self, tenant_id: str):
        super().__init__(
            f"Tenant '{tenant_id}' has been deleted; its schemas and memories "
            "are not written until the tenant is created again"
        )
        self.tenant_id = tenant_id


def _deletion_coordinates(tenant_id: str, service: str = TENANT_DELETIONS_SERVICE):
    from cogniverse_sdk.interfaces.config_store import ConfigScope

    return (
        SYSTEM_TENANT_ID,
        ConfigScope.SYSTEM,
        service,
        canonical_tenant_id(tenant_id),
    )


def _pending_coordinates(tenant_id: str):
    return _deletion_coordinates(tenant_id, PENDING_TENANT_DELETIONS_SERVICE)


def mark_tenant_deleted(store, tenant_id: str) -> None:
    """Durably mark ``tenant_id`` deleted, its delete pending until
    :func:`complete_tenant_delete`; marking it again is a no-op.

    A store failure raises, with nothing marked: the pending record is
    written first and means nothing without the marker.
    """
    store.put_immutable_config(*_pending_coordinates(tenant_id), dict(_PENDING))
    store.put_immutable_config(*_deletion_coordinates(tenant_id), dict(_DELETED))


def complete_tenant_delete(store, tenant_id: str) -> None:
    """Record that every step of the tenant's delete has completed; the
    marker stays until :func:`clear_tenant_deleted`. A store failure raises."""
    store.delete_config(*_pending_coordinates(tenant_id))


def clear_tenant_deleted(store, tenant_id: str) -> bool:
    """Remove the deletion marker, and its pending record with it, so the
    tenant can be created again.

    Returns False when the tenant was not marked deleted.
    """
    if not store.delete_config(*_deletion_coordinates(tenant_id)):
        return False
    store.delete_config(*_pending_coordinates(tenant_id))
    return True


def tenant_is_deleted(store, tenant_id: str) -> bool:
    """Whether ``tenant_id`` is marked deleted, read from the store now.

    A store outage raises: an unreadable marker is never taken for "not
    deleted".
    """
    return store.get_immutable_config(*_deletion_coordinates(tenant_id)) is not None


def tenant_delete_pending(store, tenant_id: str) -> bool:
    """Whether ``tenant_id`` is marked deleted and its delete has not
    completed, read from the store now. A store outage raises."""
    return (
        tenant_is_deleted(store, tenant_id)
        and store.get_immutable_config(*_pending_coordinates(tenant_id)) is not None
    )


def raise_if_tenant_deleted(store, tenant_id: str) -> None:
    """Raise :class:`TenantDeletedError` when ``tenant_id`` is marked deleted."""
    if tenant_is_deleted(store, tenant_id):
        raise TenantDeletedError(canonical_tenant_id(tenant_id))
