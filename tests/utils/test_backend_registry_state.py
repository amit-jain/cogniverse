"""The registry table helpers and the shadow detector the root conftest runs
after every test."""

import pytest

from cogniverse_core.registries.backend_registry import (
    BackendRegistry,
    get_backend_registry,
)
from tests.utils.backend_registry_state import (
    BACKEND_TABLES,
    restore_backend_tables,
    save_backend_tables,
    shadowed_backend_tables,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


class _Marker:
    pass


def test_the_detector_names_a_table_assigned_through_the_singleton():
    registry = get_backend_registry()
    try:
        registry._full_backends = dict(BackendRegistry._full_backends)
        registry._search_backends = dict(BackendRegistry._search_backends)
        shadowed = shadowed_backend_tables()
    finally:
        for name in BACKEND_TABLES:
            vars(registry).pop(name, None)

    assert (shadowed, shadowed_backend_tables()) == (
        ["_search_backends", "_full_backends"],
        [],
    )


def test_restore_puts_the_saved_entries_back_into_the_class_tables():
    tables = tuple(getattr(BackendRegistry, name) for name in BACKEND_TABLES)
    saved = save_backend_tables()
    try:
        BackendRegistry._ingestion_backends["state-test"] = _Marker
        BackendRegistry._full_backends.clear()
    finally:
        restore_backend_tables(saved)

    # Restored in place: the class keeps the same dict objects, holding the
    # saved entries, and no instance attribute shadows them.
    assert (
        tuple(dict(getattr(BackendRegistry, name)) for name in BACKEND_TABLES),
        [
            getattr(BackendRegistry, name) is t
            for name, t in zip(BACKEND_TABLES, tables)
        ],
        shadowed_backend_tables(),
    ) == (saved, [True, True, True], [])
