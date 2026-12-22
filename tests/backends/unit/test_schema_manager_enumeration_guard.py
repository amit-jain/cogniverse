"""A config-server enumeration failure must be fatal for redeploy paths.

delete_schema (and the other tenant-schema redeploy paths) replace the whole
application package with metadata + a computed survivor set. If
list_deployed_document_types swallows a config-server outage to an empty list,
the survivor computation reads "no other schemas deployed" and the redeploy
drops every peer-tenant schema and destroys its documents. The enumeration
failure must raise so the delete refuses instead of guessing.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _manager(schema_registry=None) -> VespaSchemaManager:
    return VespaSchemaManager(
        backend_endpoint="http://localhost",
        backend_port=19071,
        schema_registry=schema_registry,
    )


def test_enumeration_failure_raises_when_requested(monkeypatch):
    manager = _manager()

    def _boom(*a, **k):
        raise requests.exceptions.ConnectionError("config server down")

    monkeypatch.setattr(requests, "get", _boom)

    # Default: swallow to [] (benign callers fall back to the registry).
    assert manager.list_deployed_document_types() == []
    # Redeploy callers demand the truth — a failed probe must raise, not read
    # as an authoritative empty deployment.
    with pytest.raises(requests.exceptions.ConnectionError):
        manager.list_deployed_document_types(raise_on_failure=True)


def test_delete_schema_refuses_and_does_not_deploy_on_outage(monkeypatch):
    manager = _manager(schema_registry=MagicMock())

    # Reach the enumeration guard: a target carrying the canonical suffix and
    # an empty registry survivor set.
    monkeypatch.setattr(
        manager, "get_tenant_schema_name", lambda t, b: f"{b}_acme_acme"
    )
    monkeypatch.setattr(manager, "_get_existing_tenant_schemas", lambda: [])

    # The package is built inside the real deploy, under the deployment lease;
    # spy on the POST so an outage has to refuse before anything is activated.
    post_spy = MagicMock()
    monkeypatch.setattr(manager, "_post_package", post_spy)

    # The config-server probe fails mid-delete.
    def _boom(*a, **k):
        raise requests.exceptions.ConnectionError("config server down")

    monkeypatch.setattr(requests, "get", _boom)

    with pytest.raises(RuntimeError, match="Cannot enumerate Vespa-deployed schemas"):
        manager.delete_schema("acme", "knowledge_graph")

    # The redeploy that would have dropped peer-tenant schemas never ran.
    post_spy.assert_not_called()


def test_upload_metadata_schemas_defaults_to_removal_disabled():
    """The metadata deploy must default to refusing a schema-dropping deploy:
    a merge that misses a peer tenant's not-yet-registered schema fails loudly
    rather than destroying its documents. Only a deliberate cleanup passes True.
    """
    import inspect

    sig = inspect.signature(VespaSchemaManager.upload_metadata_schemas)
    assert sig.parameters["allow_schema_removal"].default is False


def test_rebuilding_the_tenant_schemas_logs_one_line(caplog):
    """A package rebuild names how many schemas it carries in one record,
    not one per schema: a cluster holds over a hundred."""
    import json
    from types import SimpleNamespace

    definition = json.loads(
        open("configs/schemas/wiki_pages_schema.json", encoding="utf-8").read()
    )
    rows = [
        SimpleNamespace(
            full_schema_name=f"wiki_pages_t{index}",
            schema_definition=json.dumps(
                {**definition, "name": f"wiki_pages_t{index}"}
            ),
        )
        for index in range(3)
    ]
    registry = MagicMock()
    registry._get_all_schemas.return_value = rows
    manager = _manager(schema_registry=registry)
    caplog.set_level("DEBUG", logger=manager._logger.name)

    schemas = manager._get_existing_tenant_schemas()

    assert [schema.name for schema in schemas] == [
        "wiki_pages_t0",
        "wiki_pages_t1",
        "wiki_pages_t2",
    ]
    assert [
        (record.levelname, record.getMessage())
        for record in caplog.records
        if record.name == manager._logger.name
    ] == [("INFO", "Rebuilding 3 registered tenant schemas for the package")]
