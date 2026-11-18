"""Save and restore ``BackendRegistry``'s backend tables in place.

The tables are class attributes the registry reads through ``cls``. Assigning a
saved copy through the singleton instance creates instance attributes that
shadow them: the fixture that did it reads its own copy while the registry
keeps the mutated class table, and every later test in the process inherits
both.
"""

from __future__ import annotations

import sys

BACKEND_TABLES = ("_ingestion_backends", "_search_backends", "_full_backends")
_REGISTRY_MODULE = "cogniverse_core.registries.backend_registry"


def save_backend_tables() -> tuple[dict, ...]:
    from cogniverse_core.registries.backend_registry import BackendRegistry

    return tuple(dict(getattr(BackendRegistry, name)) for name in BACKEND_TABLES)


def restore_backend_tables(saved: tuple[dict, ...]) -> None:
    from cogniverse_core.registries.backend_registry import BackendRegistry

    for name, original in zip(BACKEND_TABLES, saved, strict=True):
        table = getattr(BackendRegistry, name)
        table.clear()
        table.update(original)


def shadowed_backend_tables() -> list[str]:
    """The backend tables the registry singleton holds as instance attributes;
    empty when the registry module was never imported."""
    module = sys.modules.get(_REGISTRY_MODULE)
    instance = module.BackendRegistry._instance if module is not None else None
    if instance is None:
        return []
    return [name for name in BACKEND_TABLES if name in vars(instance)]
