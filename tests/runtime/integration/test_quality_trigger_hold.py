"""Holds on the quality monitor's triggers, against a real Vespa config store,
and the operator CLI that takes and releases them."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_runtime.quality_trigger_hold import (
    HOLD_SERVICE,
    TriggerHold,
    active_trigger_holds,
    hold_triggers,
    release_triggers,
)
from cogniverse_sdk.interfaces.config_store import (
    ConfigScope,
    ConfigStoreUnavailableError,
)
from cogniverse_vespa.config.config_store import VespaConfigStore

pytestmark = pytest.mark.integration


def _clear_holds(store: VespaConfigStore) -> None:
    for entry in store.list_configs(SYSTEM_TENANT_ID, ConfigScope.SYSTEM, HOLD_SERVICE):
        store.delete_config(
            SYSTEM_TENANT_ID, ConfigScope.SYSTEM, HOLD_SERVICE, entry.config_key
        )


@pytest.fixture
def store(vespa_instance):
    """A config store whose trigger holds this test owns: none before, none
    left after."""
    store = VespaConfigStore(
        backend_url="http://localhost", backend_port=vespa_instance["http_port"]
    )
    _clear_holds(store)
    yield store
    _clear_holds(store)


@pytest.fixture
def dead_store():
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    return VespaConfigStore(backend_url="http://localhost", backend_port=port)


def test_a_hold_stands_until_its_holder_releases_it(store):
    now = datetime.now(timezone.utc)
    until = now + timedelta(hours=1)

    hold = hold_triggers(store, "e2e-session-a", until)
    persisted = store.get_config(
        SYSTEM_TENANT_ID, ConfigScope.SYSTEM, HOLD_SERVICE, "e2e-session-a"
    )
    standing = active_trigger_holds(store, now)
    released = release_triggers(store, "e2e-session-a")
    after = active_trigger_holds(store, now)
    released_again = release_triggers(store, "e2e-session-a")

    assert hold == TriggerHold(until=until, holder="e2e-session-a")
    assert persisted.config_value == {
        "holder": "e2e-session-a",
        "until": until.isoformat(),
    }
    assert standing == (hold,)
    assert (released, after, released_again) == (True, (), False)


def test_a_hold_lapses_at_its_expiry(store):
    until = datetime.now(timezone.utc) + timedelta(minutes=5)
    hold = hold_triggers(store, "e2e-session-a", until)

    assert active_trigger_holds(store, until - timedelta(microseconds=1)) == (hold,)
    assert active_trigger_holds(store, until) == ()


def test_holders_release_only_their_own_hold_and_list_soonest_first(store):
    now = datetime.now(timezone.utc)
    later = hold_triggers(store, "e2e-sweep-1", now + timedelta(hours=2))
    sooner = hold_triggers(store, "e2e-session-b", now + timedelta(hours=1))

    both = active_trigger_holds(store, now)
    release_triggers(store, "e2e-sweep-1")

    assert both == (sooner, later)
    assert active_trigger_holds(store, now) == (sooner,)


def test_holding_again_moves_the_holders_expiry(store):
    now = datetime.now(timezone.utc)
    hold_triggers(store, "e2e-session-a", now + timedelta(hours=1))
    moved = hold_triggers(store, "e2e-session-a", now + timedelta(minutes=10))

    assert active_trigger_holds(store, now) == (moved,)
    assert moved.until == now + timedelta(minutes=10)


def test_a_hold_names_a_plain_holder_and_an_aware_expiry(store):
    until = datetime.now(timezone.utc) + timedelta(hours=1)

    with pytest.raises(ValueError) as unnamed:
        hold_triggers(store, "", until)
    with pytest.raises(ValueError) as quoted:
        hold_triggers(store, 'e2e" or true', until)
    with pytest.raises(ValueError) as naive:
        hold_triggers(store, "e2e-session-a", until.replace(tzinfo=None))

    assert str(unnamed.value) == (
        "a trigger holder is 1-128 letters, digits, '_', '.' or '-' starting "
        "with a letter or digit, not ''"
    )
    assert str(quoted.value) == (
        "a trigger holder is 1-128 letters, digits, '_', '.' or '-' starting "
        "with a letter or digit, not 'e2e\" or true'"
    )
    assert str(naive.value) == "a trigger hold expires at a timezone-aware time"
    assert active_trigger_holds(store, datetime.now(timezone.utc)) == ()


def test_concurrent_holders_never_lose_one_anothers_holds(store):
    """Eight holders write at once, then half release while the other half
    hold again: each record is its holder's alone, so no write is lost."""
    now = datetime.now(timezone.utc)
    holders = [f"e2e-session-{i}" for i in range(8)]
    until = {h: now + timedelta(minutes=10 + i) for i, h in enumerate(holders)}
    barrier = threading.Barrier(len(holders))

    def hold(holder):
        barrier.wait(timeout=30)
        return hold_triggers(store, holder, until[holder])

    with ThreadPoolExecutor(max_workers=len(holders)) as pool:
        held = list(pool.map(hold, holders))
    standing = active_trigger_holds(store, now)

    releasing, keeping = holders[:4], holders[4:]
    moved = {h: until[h] + timedelta(hours=1) for h in keeping}

    def churn(holder):
        barrier.wait(timeout=30)
        if holder in releasing:
            return release_triggers(store, holder)
        return hold_triggers(store, holder, moved[holder])

    with ThreadPoolExecutor(max_workers=len(holders)) as pool:
        churned = list(pool.map(churn, holders))

    assert standing == tuple(held)
    assert churned[:4] == [True] * 4
    assert churned[4:] == [TriggerHold(until=moved[h], holder=h) for h in keeping]
    assert active_trigger_holds(store, now) == tuple(churned[4:])


def test_an_unreachable_store_raises_instead_of_reading_as_no_holds(dead_store):
    now = datetime.now(timezone.utc)

    with pytest.raises(ConfigStoreUnavailableError) as read:
        active_trigger_holds(dead_store, now)
    with pytest.raises(ConfigStoreUnavailableError) as write:
        hold_triggers(dead_store, "e2e-session-a", now + timedelta(hours=1))

    assert str(read.value).startswith(
        "Failed to read Vespa config visit after 5 attempts over "
    )
    assert "service+%3D%3D+%22quality_trigger_hold%22" in str(read.value)
    assert str(write.value).startswith(
        "Failed to read the version counter of config "
        "__system__:system:quality_trigger_hold:e2e-session-a: ConnectError: "
    )


def _cli(vespa_instance, *args: str) -> subprocess.CompletedProcess:
    """``optimization_cli`` as an operator runs it in the runtime pod, against
    this module's config store."""
    return subprocess.run(
        [sys.executable, "-m", "cogniverse_runtime.optimization_cli", *args],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "BACKEND_URL": "http://localhost",
            "BACKEND_PORT": str(vespa_instance["http_port"]),
        },
        timeout=300,
    )


def test_the_cli_takes_and_releases_a_hold_and_reads_it_back(store, vespa_instance):
    other = hold_triggers(
        store, "e2e-sweep-1", datetime.now(timezone.utc) + timedelta(hours=24)
    )
    before = datetime.now(timezone.utc)
    held = _cli(
        vespa_instance,
        "--mode",
        "hold-quality-triggers",
        "--holder",
        "e2e-session-cli",
        "--hold-seconds",
        "3600",
    )
    after = datetime.now(timezone.utc)
    assert held.returncode == 0, held.stderr[-3000:]
    held_doc = json.loads(held.stdout)
    until = datetime.fromisoformat(held_doc["until"])
    standing = active_trigger_holds(store, after)

    released = _cli(
        vespa_instance,
        "--mode",
        "release-quality-triggers",
        "--holder",
        "e2e-session-cli",
    )
    assert released.returncode == 0, released.stderr[-3000:]
    released_again = _cli(
        vespa_instance,
        "--mode",
        "release-quality-triggers",
        "--holder",
        "e2e-session-cli",
    )
    assert released_again.returncode == 0, released_again.stderr[-3000:]

    assert before + timedelta(seconds=3600) <= until <= after + timedelta(seconds=3600)
    assert held_doc == {
        "status": "success",
        "holder": "e2e-session-cli",
        "until": until.isoformat(),
        "holds": [
            {"holder": "e2e-session-cli", "until": until.isoformat()},
            {"holder": "e2e-sweep-1", "until": other.until.isoformat()},
        ],
    }
    assert standing == (TriggerHold(until=until, holder="e2e-session-cli"), other)
    remaining = [{"holder": "e2e-sweep-1", "until": other.until.isoformat()}]
    assert json.loads(released.stdout) == {
        "status": "success",
        "holder": "e2e-session-cli",
        "released": True,
        "holds": remaining,
    }
    assert json.loads(released_again.stdout) == {
        "status": "success",
        "holder": "e2e-session-cli",
        "released": False,
        "holds": remaining,
    }


def test_the_cli_refuses_a_hold_that_never_expires(store, vespa_instance):
    refused = _cli(
        vespa_instance,
        "--mode",
        "hold-quality-triggers",
        "--holder",
        "e2e-session-cli",
        "--hold-seconds",
        "0",
    )

    assert refused.returncode == 1
    assert refused.stdout == ""
    assert refused.stderr.splitlines()[-1] == (
        "Error: --hold-seconds must be positive, not 0"
    )
    assert active_trigger_holds(store, datetime.now(timezone.utc)) == ()
