"""Which of a tenant's backend profiles the runtime can serve."""

import dataclasses
from typing import Any, Callable, Dict, List, Optional

from cogniverse_core.common.tenant_utils import require_tenant_id
from cogniverse_foundation.config.unified_config import (
    PROFILE_EMBEDDING_SERVICE_UNCONFIGURED,
    PROFILE_SCHEMA_NOT_DEPLOYED,
    PROFILE_SERVABLE,
    BackendProfileConfig,
    profile_base_schema_name,
    profile_embedding_service,
    profile_servability,
)

PROFILE_TYPE_ORDER = {
    "video": 0,
    "document": 1,
    "image": 2,
    "audio": 3,
    "code": 4,
    "wiki": 5,
}


@dataclasses.dataclass(frozen=True)
class ProfileServability:
    """A tenant's profile and whether the runtime can serve it."""

    name: str
    profile: BackendProfileConfig
    state: str


def tenant_profile_servability(
    config_manager: Any,
    tenant_id: str,
    deployed_names: Optional[Callable[[str], frozenset[str]]] = None,
) -> List[ProfileServability]:
    """The tenant's profiles with their servability state, in selection order.

    The tenant's profiles are the ones it stored and, for each schema it has
    deployed that none of those reads, the search profiles of its catalog
    (shipped and system profiles) declaring that schema: registration deploys
    the built-in video profile's schema without storing that profile. A schema
    a stored profile reads belongs to the tenant's own profiles, whose encoder
    wrote its documents. Each profile carries its catalog definition (stored
    overrides on top), as search and ingestion resolve it.

    A profile is servable only when its embedding service resolves to a URL AND
    the tenant's schema for it is deployed; the two failures are separate
    states so a caller reports which one it hit. Deployment is read from the
    schema registry, so a registry outage raises rather than reporting the
    tenant's schemas as undeployed. ``deployed_names(tenant_id)`` answers it
    in place of that read: the serving path passes
    ``DeployedSchemaNames.names``, whose answer may be as old as its
    staleness bound.
    """
    from cogniverse_core.registries.schema_registry import (
        tenant_deployed_schema_names,
    )
    from cogniverse_foundation.config.utils import ConfigUtils

    tenant_id = require_tenant_id(tenant_id, source="ProfileSelectionInput")
    stored = config_manager.list_backend_profiles(tenant_id)
    system_config = config_manager.get_system_config()
    service_urls = getattr(system_config, "inference_service_urls", None)
    if not isinstance(stored, dict) or not isinstance(service_urls, dict):
        raise TypeError(
            "ConfigManager must expose dict backend profiles and dict "
            "inference_service_urls"
        )
    catalog = {
        name: (profile, profile.to_dict())
        for name, profile in ConfigUtils(tenant_id, config_manager)
        .backend_profiles()
        .items()
    }
    deployed = (
        tenant_deployed_schema_names(config_manager, tenant_id)
        if deployed_names is None
        else deployed_names(tenant_id)
    )
    claimed = {
        profile_base_schema_name(name, data)
        for name, (_, data) in catalog.items()
        if name in stored
    }

    def _is_tenant_profile(name: str, data: Dict[str, Any]) -> bool:
        if name in stored:
            return True
        schema = profile_base_schema_name(name, data)
        return (
            str(data.get("type") or "").lower() in PROFILE_TYPE_ORDER
            and schema in deployed
            and schema not in claimed
        )

    rows = [
        ProfileServability(
            name=name,
            profile=profile,
            state=profile_servability(name, data, service_urls, deployed),
        )
        for name, (profile, data) in catalog.items()
        if _is_tenant_profile(name, data)
    ]

    def _sort_key(row: ProfileServability) -> tuple[int, str]:
        profile_type = (row.profile.type or "").lower()
        return (
            PROFILE_TYPE_ORDER.get(profile_type, len(PROFILE_TYPE_ORDER)),
            row.name,
        )

    return sorted(rows, key=_sort_key)


def servable_tenant_profiles(
    config_manager: Any,
    tenant_id: str,
    deployed_names: Optional[Callable[[str], frozenset[str]]] = None,
) -> List[tuple[str, BackendProfileConfig]]:
    """The tenant's servable profiles as ``(name, profile)``, in selection order."""
    return [
        (row.name, row.profile)
        for row in tenant_profile_servability(config_manager, tenant_id, deployed_names)
        if row.state == PROFILE_SERVABLE
    ]


def tenant_usable_profile_names(config_manager: Any, tenant_id: str) -> List[str]:
    """Return the tenant-scoped profiles the runtime can actually serve."""
    rows = tenant_profile_servability(config_manager, tenant_id)
    usable = [row.name for row in rows if row.state == PROFILE_SERVABLE]
    if usable:
        return usable

    tenant_id = require_tenant_id(tenant_id, source="ProfileSelectionInput")
    configured = ", ".join(sorted(row.name for row in rows)) or "<none>"
    message = (
        f"No usable backend profiles are configured for tenant "
        f"{tenant_id!r}; configured profiles={configured}"
    )
    missing_services = [
        f"{row.name}:{profile_embedding_service(row.profile.to_dict())}"
        for row in sorted(rows, key=lambda row: row.name)
        if row.state == PROFILE_EMBEDDING_SERVICE_UNCONFIGURED
    ]
    if missing_services:
        message += f"; missing inference services={', '.join(missing_services)}"
    undeployed = [
        f"{row.name}:{profile_base_schema_name(row.name, row.profile.to_dict())}"
        for row in sorted(rows, key=lambda row: row.name)
        if row.state == PROFILE_SCHEMA_NOT_DEPLOYED
    ]
    if undeployed:
        message += f"; undeployed schemas={', '.join(undeployed)}"
    raise ValueError(message)
