"""Refuse a collected test whose node id is longer than ``MAX_NODE_ID_CHARS``.

pytest builds a parametrized test's id from its parameter values, so a test
parametrized with data (a WAV file as base64, a page of text) gets a node id
as long as the data. CI runs pytest with ``-v``, which prints every node id as
one output line, and the GitHub Actions runner stops processing a job's output
on a line of about a megabyte: the step's own timeout then never fires and the
job is cancelled at its limit with no log. Such parameters take short
``ids=``.
"""

from __future__ import annotations

import pytest

MAX_NODE_ID_CHARS = 512


def oversized_node_ids(items) -> list[tuple[str, int]]:
    """``(node id, length)`` of every item whose node id is over the limit."""
    return [
        (item.nodeid, len(item.nodeid))
        for item in items
        if len(item.nodeid) > MAX_NODE_ID_CHARS
    ]


def pytest_collection_modifyitems(session, config, items) -> None:
    found = oversized_node_ids(items)
    if found:
        listed = "\n".join(
            f"  {nodeid[:160]}... ({length} chars)" for nodeid, length in found
        )
        raise pytest.UsageError(
            f"{len(found)} test node ids are longer than {MAX_NODE_ID_CHARS} "
            "characters; give their parametrize values short ids=:\n" + listed
        )
