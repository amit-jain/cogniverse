"""The ColPali indexes keep their vectors on disk; the default ones do not.

ColPali is switched off by default, so its stored vectors must not hold the
search node's memory. A paged vector is read back from disk when a search
touches it, which a default profile's searches must never wait for."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cogniverse_vespa.json_schema_parser import JsonSchemaParser
from tests.fixtures.colpali_opt_in import COLPALI_SCHEMAS

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
PROFILES = json.loads((CONFIGS / "config.json").read_text())["backend"]


def _definition(schema_name: str) -> dict:
    return json.loads((CONFIGS / "schemas" / f"{schema_name}_schema.json").read_text())


def _vectors(definition: dict) -> list[dict]:
    return [f for f in definition["document"]["fields"] if "tensor" in f["type"]]


def test_the_opt_in_service_embeds_four_indexes():
    assert len(COLPALI_SCHEMAS) == 4


@pytest.mark.parametrize("schema_name", sorted(COLPALI_SCHEMAS))
def test_colpali_vectors_render_paged_and_without_a_search_index(schema_name):
    definition = _definition(schema_name)
    rendered = JsonSchemaParser().parse_schema(definition).schema_to_text
    # The page schema names its vectors for the model.
    prefix = "colpali_" if "colpali_embedding" in rendered else ""

    assert [(f["name"], f["type"]) for f in _vectors(definition)] == [
        (f"{prefix}embedding", "tensor<bfloat16>(patch{}, v[320])"),
        (f"{prefix}embedding_binary", "tensor<int8>(patch{}, v[40])"),
    ]
    for field in _vectors(definition):
        block = (
            f"        field {field['name']} type {field['type']} {{\n"
            "            indexing: attribute\n"
            "            attribute {\n"
            "                paged\n"
            "            }\n"
            "        }\n"
        )
        assert rendered.count(block) == 1
    assert "hnsw" not in rendered.lower()


def test_no_default_profile_reads_its_vectors_from_disk():
    names = []
    for default in PROFILES["default_profiles"].values():
        names += [default["profile"], *default.get("beside", [])]
    schemas = [PROFILES["profiles"][name]["schema_name"] for name in names]

    paged = {
        schema: [
            f["name"]
            for f in _vectors(_definition(schema))
            if "paged" in f.get("attribute", [])
        ]
        for schema in schemas
    }

    assert paged == {schema: [] for schema in schemas}
    assert set(schemas).isdisjoint(COLPALI_SCHEMAS)
