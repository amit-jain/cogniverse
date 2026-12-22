"""Admin and config writes stay correct across the runtime's worker processes.

Boots the image's own command with two uvicorn workers against the test Vespa,
a test-owned Redis and a test-owned Phoenix, as ``test_runtime_worker_processes``
does, and
drives the admin routes over connections pinned to each worker — which worker
serves a connection is read from ``/proc``, never from the runtime's answer.
The stored records are read from the config store directly.
"""

from __future__ import annotations

import http.client
import json
import subprocess
import threading
import time
import uuid
from types import SimpleNamespace

import pytest

from cogniverse_sdk.interfaces.config_store import ConfigScope
from cogniverse_vespa.config.config_store import VespaConfigStore
from tests.runtime.integration.test_runtime_worker_processes import (
    WORKERS,
    _records,
    _runtime,
    _serving,
    _serving_worker,
    _settled,
)

pytestmark = pytest.mark.integration

# Connections opened before every worker holds the share a test asks for; the
# kernel spreads new connections over the workers' listening sockets. uvicorn
# closes a connection idle for 5 s, so each phase of a test pins its own.
MAX_CONNECTIONS = 200


@pytest.fixture(scope="module")
def runtime(
    tmp_path_factory,
    workflow_state_redis_url,
    vespa_instance,
    phoenix_container,
    semantic_embedder_env,
):
    with _runtime(
        tmp_path_factory.mktemp("admin_state"),
        workflow_state_redis_url,
        extra_env={
            # No inference service is configured: the invite test asserts the
            # Mem0 refusal that names exactly this empty set.
            "INFERENCE_SERVICE_URLS": json.dumps({}),
            # Neither on Phoenix's default ports, as the chart's are: the
            # telemetry reads go to the HTTP endpoint named, not one derived
            # from the OTLP one.
            "TELEMETRY_OTLP_ENDPOINT": phoenix_container["otlp_endpoint"],
            "TELEMETRY_HTTP_ENDPOINT": phoenix_container["http_endpoint"],
        },
        embedder_env=semantic_embedder_env,
    ) as (
        process,
        log,
        port,
    ):
        workers = _serving(process, log)
        assert len(workers) == WORKERS
        yield SimpleNamespace(process=process, log=log, port=port, workers=workers)


@pytest.fixture
def store(vespa_instance):
    store = VespaConfigStore(
        backend_url="http://localhost", backend_port=vespa_instance["http_port"]
    )
    yield store
    store.close()


def _request(
    connection: http.client.HTTPConnection, method: str, path: str, body=None
) -> tuple[int, dict]:
    payload = None if body is None else json.dumps(body)
    headers = {} if body is None else {"Content-Type": "application/json"}
    connection.request(method, path, body=payload, headers=headers)
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def _pinned(runtime, per_worker: int) -> dict[int, list[http.client.HTTPConnection]]:
    """``per_worker`` open connections served by each worker, keyed by pid."""
    pinned: dict[int, list[http.client.HTTPConnection]] = {
        pid: [] for pid in runtime.workers
    }
    extra = []
    for _ in range(MAX_CONNECTIONS):
        if all(len(held) == per_worker for held in pinned.values()):
            break
        connection = http.client.HTTPConnection("127.0.0.1", runtime.port, timeout=120)
        # Answered once, so the serving worker has accepted the connection.
        assert _request(connection, "GET", "/health/live") == (200, {"status": "alive"})
        owner = _serving_worker(runtime.port, connection, runtime.workers)
        if len(pinned[owner]) < per_worker:
            pinned[owner].append(connection)
        else:
            extra.append(connection)
    for connection in extra:
        connection.close()
    assert {pid: len(held) for pid, held in pinned.items()} == {
        pid: per_worker for pid in runtime.workers
    }
    return pinned


def _close(pinned) -> None:
    for held in pinned.values():
        for connection in held:
            connection.close()


def _tenant(label: str) -> str:
    name = f"workers{label}{uuid.uuid4().hex[:8]}"
    return f"{name}:{name}"


def _record(store: VespaConfigStore, tenant: str, key: str):
    return store.get_config(tenant, ConfigScope.SYSTEM, "admin_overrides", key)


def _concurrently(calls) -> list:
    """Run each call on its own thread, released together by one barrier."""
    barrier = threading.Barrier(len(calls))
    results: list = [None] * len(calls)

    def run(index, call):
        barrier.wait(timeout=60)
        results[index] = call()

    threads = [
        threading.Thread(target=run, args=(index, call))
        for index, call in enumerate(calls)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=300)
    assert [thread.is_alive() for thread in threads] == [False] * len(threads)
    return results


class TestAdminOverridesAcrossWorkers:
    def test_a_pin_quota_put_on_one_worker_is_what_the_other_serves(
        self, runtime, store
    ):
        tenant = _tenant("pinq")
        pinned = _pinned(runtime, 1)
        first, second = (pinned[pid][0] for pid in runtime.workers)
        path = f"/admin/tenants/{tenant}/pin_quotas"
        try:
            put_first = _request(first, "PUT", path, {"user": 7})
            read_second = _request(second, "GET", path)
            put_second = _request(second, "PUT", path, {"tenant_admin": 9})
            read_first = _request(first, "GET", path)
        finally:
            _close(pinned)

        set_user = {"user": 7, "tenant_admin": 500, "org_admin": -1}
        both = {"user": 7, "tenant_admin": 9, "org_admin": -1}
        # What the other worker serves first: the cross-process read is the
        # contract under test.
        assert read_second == (200, {"tenant_id": tenant, "quotas": set_user})
        assert read_first == (200, {"tenant_id": tenant, "quotas": both})
        assert put_first == (200, {"tenant_id": tenant, "quotas": set_user})
        assert put_second == (200, {"tenant_id": tenant, "quotas": both})
        stored = _record(store, tenant, "pin_quotas")
        assert (stored.version, stored.config_value) == (2, both)

    def test_concurrent_variant_puts_on_both_workers_keep_every_selection(
        self, runtime, store
    ):
        tenant = _tenant("variants")
        per_worker = 8
        pinned = _pinned(runtime, per_worker)
        connections = [
            (pid, connection) for pid in runtime.workers for connection in pinned[pid]
        ]
        path = f"/admin/tenants/{tenant}/signature_variants"
        try:
            answers = _concurrently(
                [
                    lambda index=index, connection=connection: _request(
                        connection,
                        "PUT",
                        f"{path}/agent{index}",
                        {"variant_id": f"variant{index}"},
                    )
                    for index, (_, connection) in enumerate(connections)
                ]
            )
        finally:
            _close(pinned)
        readers = _pinned(runtime, 1)
        try:
            reads = {pid: _request(readers[pid][0], "GET", path) for pid in readers}
        finally:
            _close(readers)

        expected = {f"agent{index}": f"variant{index}" for index in range(len(answers))}
        assert [status for status, _ in answers] == [200] * len(connections)
        # The PUT that landed last answered with every selection.
        assert [body["selections"] for _, body in answers].count(expected) == 1
        assert reads == {
            pid: (200, {"tenant_id": tenant, "selections": expected})
            for pid in runtime.workers
        }
        stored = _record(store, tenant, "signature_variants")
        assert (stored.version, stored.config_value) == (len(connections), expected)

    def test_concurrent_pin_quota_puts_on_both_workers_keep_every_field(
        self, runtime, store
    ):
        tenant = _tenant("pinqrace")
        first, second = runtime.workers
        roles = ["user", "tenant_admin", "org_admin"]
        path = f"/admin/tenants/{tenant}/pin_quotas"
        rounds = 4
        observed = []
        for round_index in range(rounds):
            pinned = _pinned(runtime, 2)
            # The three PUTs of a round alternate workers, shifting each round.
            rotation = [
                pinned[first][0],
                pinned[second][0],
                pinned[first][1],
                pinned[second][1],
            ]
            values = {
                role: 10 * (offset + 1) + round_index
                for offset, role in enumerate(roles)
            }
            try:
                answers = _concurrently(
                    [
                        lambda role=role, connection=rotation[(round_index + offset) % len(rotation)]: (
                            _request(connection, "PUT", path, {role: values[role]})
                        )
                        for offset, role in enumerate(roles)
                    ]
                )
            finally:
                _close(pinned)
            readers = _pinned(runtime, 1)
            try:
                observed.append(
                    (
                        [status for status, _ in answers],
                        values,
                        _request(readers[first][0], "GET", path),
                        _request(readers[second][0], "GET", path),
                    )
                )
            finally:
                _close(readers)

        for statuses, values, read_first, read_second in observed:
            assert statuses == [200, 200, 200]
            assert read_first == (200, {"tenant_id": tenant, "quotas": values})
            assert read_second == (200, {"tenant_id": tenant, "quotas": values})
        stored = _record(store, tenant, "pin_quotas")
        assert (stored.version, stored.config_value) == (
            3 * rounds,
            observed[-1][1],
        )


class TestProfilesAcrossWorkers:
    def test_profile_creates_on_both_workers_all_persist(self, runtime, store):
        tenant = _tenant("profiles")
        per_worker = 3
        pinned = _pinned(runtime, per_worker)
        connections = [c for pid in runtime.workers for c in pinned[pid]]
        names = [f"workers_profile_{index}" for index in range(len(connections))]

        def create(connection, name):
            return _request(
                connection,
                "POST",
                "/admin/profiles",
                {
                    "profile_name": name,
                    "tenant_id": tenant,
                    "type": "video",
                    "schema_name": "video_embeddinggemma2_sv_chunk_30s",
                    "embedding_model": "google/embeddinggemma-2",
                    "embedding_type": "single_vector",
                    "model_loader": "embeddinggemma2",
                    "extra_config": {"default_ranking": "default"},
                    "deploy_schema": False,
                },
            )

        try:
            answers = _concurrently(
                [
                    lambda connection=connection, name=name: create(connection, name)
                    for connection, name in zip(connections, names)
                ]
            )
        finally:
            _close(pinned)
        readers = _pinned(runtime, 1)
        try:
            listed = {
                pid: _request(
                    readers[pid][0], "GET", f"/admin/profiles?tenant_id={tenant}"
                )
                for pid in runtime.workers
            }
        finally:
            _close(readers)

        assert [status for status, _ in answers] == [201] * len(names), answers
        # Each create reports the version it wrote, not a later read.
        assert sorted(body["version"] for _, body in answers) == list(
            range(1, len(names) + 1)
        )
        for pid, (status, body) in listed.items():
            assert status == 200, (pid, body)
            assert sorted(
                profile["profile_name"] for profile in body["profiles"]
            ) == sorted(names)
        stored = store.get_config(
            tenant, ConfigScope.BACKEND, "backend", "backend_config"
        )
        assert sorted(stored.config_value["profiles"]) == sorted(names)
        assert stored.version == len(names)


class TestInviteAcrossWorkers:
    def test_an_invite_is_claimed_by_exactly_one_user_across_workers(
        self, runtime, store
    ):
        per_worker = 6
        pinned = _pinned(runtime, per_worker)
        connections = [c for pid in runtime.workers for c in pinned[pid]]
        try:
            status, minted = _request(
                connections[0],
                "POST",
                "/admin/messaging/invite",
                {"tenant_id": "acme:workers"},
            )
            assert status == 200
            token = minted["token"]
            answers = _concurrently(
                [
                    lambda index=index, connection=connection: _request(
                        connection,
                        "POST",
                        "/admin/messaging/register",
                        {
                            "platform": "telegram",
                            "external_user_id": f"user{index}",
                            "token": token,
                        },
                    )
                    for index, connection in enumerate(connections)
                ]
            )
        finally:
            _close(pinned)

        refused = [index for index, (status, _) in enumerate(answers) if status == 404]
        holders = [index for index in range(len(answers)) if index not in refused]
        assert len(holders) == 1, answers
        assert [answers[index] for index in refused] == [
            (404, {"detail": "invalid_token"})
        ] * (len(answers) - 1)
        record = store.get_config(
            "_system:_system",
            ConfigScope.SYSTEM,
            "messaging_gateway",
            f"invite_token_{token}",
        ).config_value
        assert record["claimed_by"] == {
            "platform": "telegram",
            "external_user_id": f"user{holders[0]}",
        }
        # The harness runs no embedding service, so the holder's mapping write
        # cannot initialise Mem0: the token stays claimed for that user and
        # unused, and only that user's retry can complete it.
        assert answers[holders[0]] == (
            503,
            {
                "detail": {
                    "error": "registration_unavailable",
                    "message": "The user mapping store did not answer; the invite "
                    "token is held for this user, retry the registration.",
                    "failure": "RuntimeError",
                }
            },
        )
        unavailable = [
            "registration_unavailable: RuntimeError: Failed to lazy-init Mem0 for "
            "tenant __system__: google/embeddinggemma-2 embeds text and is served by "
            "the 'vllm_omni_embed' inference service, which is not deployed. "
            "Available: []"
        ]
        assert (
            _settled(
                lambda: [
                    record
                    for record in _records(
                        runtime.log, "cogniverse_runtime.http_errors", "ERROR"
                    )
                    if record.startswith("registration_unavailable:")
                ],
                unavailable,
            )
            == unavailable
        )
        assert record["used"] is False


def _worker_pids(worker_ids) -> list[int]:
    """The process ids in cluster-event worker ids (``host:pid:suffix``)."""
    return sorted(int(worker_id.split(":")[-2]) for worker_id in worker_ids)


def _tenant_schemas_in_vespa(config_port: int, tenant_id: str) -> list[str]:
    """The tenant's document types the Vespa config server has deployed."""
    from cogniverse_vespa.vespa_schema_manager import VespaSchemaManager

    suffix = "_" + tenant_id.replace(":", "_")
    manager = VespaSchemaManager(
        backend_endpoint="http://localhost", backend_port=config_port
    )
    return sorted(
        name
        for name in manager.list_deployed_document_types(raise_on_failure=True)
        if name.endswith(suffix)
    )


TENANT_MANAGER_LOGGER = "cogniverse_runtime.admin.tenant_manager"


def _phoenix_names(http_endpoint: str) -> set[str]:
    from phoenix.client import Client

    return {
        project["name"] for project in Client(base_url=http_endpoint).projects.list()
    }


def _create_projects(http_endpoint: str, names) -> None:
    from phoenix.client import Client

    projects = Client(base_url=http_endpoint).projects
    for name in names:
        projects.create(name=name)


def _telemetry_projects(tenant_id: str) -> list[str]:
    """The projects a tenant's spans land in: its own and two service ones."""
    return [
        f"cogniverse-{tenant_id}",
        f"cogniverse-{tenant_id}-routing",
        f"cogniverse-{tenant_id}-synthetic_data",
    ]


def _deleted_projects_record(tenant_id: str) -> str:
    return (
        f"Deleted the telemetry projects {sorted(_telemetry_projects(tenant_id))} "
        f"of deleted tenant {tenant_id}"
    )


def _create_tenant(runtime, worker: int, tenant: str) -> tuple[int, dict]:
    pinned = _pinned(runtime, 1)
    try:
        return _request(
            pinned[worker][0],
            "POST",
            "/admin/tenants",
            {
                "tenant_id": tenant,
                "created_by": "worker-test",
                "base_schemas": ["provenance"],
            },
        )
    finally:
        _close(pinned)


def _delete_tenant(runtime, worker: int, tenant: str) -> tuple[int, dict]:
    pinned = _pinned(runtime, 1)
    try:
        return _request(pinned[worker][0], "DELETE", f"/admin/tenants/{tenant}")
    finally:
        _close(pinned)


def _pending(store: VespaConfigStore, tenant: str):
    return store.get_immutable_config(
        "__system__", ConfigScope.SYSTEM, "tenant_deletions_pending", tenant
    )


def _wait_for_phoenix(http_endpoint: str, timeout: float = 60) -> None:
    import requests

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if requests.get(http_endpoint, timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    pytest.fail(f"Phoenix at {http_endpoint} did not answer within {timeout}s")


class TestTenantDeleteAcrossWorkers:
    def test_a_tenant_deleted_on_one_worker_is_refused_on_the_other(
        self, runtime, vespa_instance, store, phoenix_container
    ):
        name = f"workersdel{uuid.uuid4().hex[:8]}"
        tenant = f"{name}:{name}"
        # Listed by the tenant's name filter, but another tenant's project.
        survivor = f"cogniverse-{tenant}x-routing"
        phoenix = phoenix_container["http_endpoint"]
        first, second = runtime.workers
        created = _create_tenant(runtime, first, tenant)
        assert created[0] == 200, created
        assert created[1]["schemas_deployed"] == ["provenance"]
        assert _tenant_schemas_in_vespa(vespa_instance["config_port"], tenant) == [
            f"provenance_{name}_{name}"
        ]
        _create_projects(phoenix, [*_telemetry_projects(tenant), survivor])

        deleted = _delete_tenant(runtime, first, tenant)
        pinned = _pinned(runtime, 1)
        try:
            refused = _request(
                pinned[second][0],
                "POST",
                "/admin/profiles/video_embeddinggemma2_sv_chunk_30s/deploy",
                {"tenant_id": tenant, "force": True},
            )
        finally:
            _close(pinned)

        assert deleted[0] == 200, deleted
        assert deleted[1]["status"] == "deleted"
        assert deleted[1]["deleted_schemas"] == [f"provenance_{name}_{name}"]
        # Both worker processes released the tenant before anything dropped.
        assert _worker_pids(deleted[1]["workers_released"]) == sorted(runtime.workers)
        assert refused == (
            410,
            {
                "detail": {
                    "error": "tenant_deleted",
                    "message": f"Tenant '{tenant}' has been deleted; its schemas "
                    "and memories are not written until the tenant is created "
                    "again.",
                    "failure": "TenantDeletedError",
                    "tenant_id": tenant,
                    "profile_name": "video_embeddinggemma2_sv_chunk_30s",
                }
            },
        )
        assert _tenant_schemas_in_vespa(vespa_instance["config_port"], tenant) == []
        # Its telemetry projects are gone from Phoenix; the other tenant's stays.
        assert _phoenix_names(phoenix) & {*_telemetry_projects(tenant), survivor} == {
            survivor
        }
        assert _settled(
            lambda: [
                record
                for record in _records(runtime.log, TENANT_MANAGER_LOGGER, "INFO")
                if record.startswith("Deleted the telemetry projects")
                and record.endswith(f" {tenant}")
            ],
            [_deleted_projects_record(tenant)],
        ) == [_deleted_projects_record(tenant)]
        assert store.get_immutable_config(
            "__system__", ConfigScope.SYSTEM, "tenant_deletions", tenant
        ).config_value == {"deleted": True}
        # Every step completed: the delete is no longer pending.
        assert _pending(store, tenant) is None

    def test_concurrent_deletes_on_both_workers_remove_only_each_tenants_projects(
        self, runtime, store, phoenix_container
    ):
        """One tenant's id begins the other's; each worker deletes one of them
        at the same moment, and each delete removes its own projects only."""
        name = f"workersconc{uuid.uuid4().hex[:8]}"
        tenants = [f"{name}:{name}", f"{name}:{name}x"]
        bystander = f"cogniverse-{name}:{name}xy-routing"
        phoenix = phoenix_container["http_endpoint"]
        first, second = runtime.workers
        assert [_create_tenant(runtime, first, tenant)[0] for tenant in tenants] == [
            200,
            200,
        ]
        _create_projects(
            phoenix,
            [*_telemetry_projects(tenants[0]), *_telemetry_projects(tenants[1])]
            + [bystander],
        )

        pinned = _pinned(runtime, 1)
        try:
            answers = _concurrently(
                [
                    lambda: _request(
                        pinned[first][0], "DELETE", f"/admin/tenants/{tenants[0]}"
                    ),
                    lambda: _request(
                        pinned[second][0], "DELETE", f"/admin/tenants/{tenants[1]}"
                    ),
                ]
            )
        finally:
            _close(pinned)

        assert [(status, body["status"]) for status, body in answers] == [
            (200, "deleted"),
            (200, "deleted"),
        ]
        assert [body["tenant_full_id"] for _, body in answers] == tenants
        assert _phoenix_names(phoenix) & {
            *_telemetry_projects(tenants[0]),
            *_telemetry_projects(tenants[1]),
            bystander,
        } == {bystander}
        for tenant in tenants:
            assert _settled(
                lambda: [
                    record
                    for record in _records(runtime.log, TENANT_MANAGER_LOGGER, "INFO")
                    if record.startswith("Deleted the telemetry projects")
                    and record.endswith(f" {tenant}")
                ],
                [_deleted_projects_record(tenant)],
            ) == [_deleted_projects_record(tenant)]
            assert _pending(store, tenant) is None

    def test_a_delete_while_phoenix_hangs_stays_pending_until_its_retry(
        self, runtime, store, phoenix_container
    ):
        """Phoenix accepts the connection and never answers: the delete drops
        the tenant, names it in an ERROR and stays pending. Its retry, once
        Phoenix answers, deletes the projects and completes it."""
        name = f"workersdown{uuid.uuid4().hex[:8]}"
        tenant = f"{name}:{name}"
        phoenix = phoenix_container["http_endpoint"]
        container = phoenix_container["container_name"]
        first, second = runtime.workers
        created = _create_tenant(runtime, first, tenant)
        assert created[0] == 200, created
        _create_projects(phoenix, _telemetry_projects(tenant))

        subprocess.run(["docker", "pause", container], check=True, timeout=60)
        try:
            deleted = _delete_tenant(runtime, first, tenant)
        finally:
            subprocess.run(["docker", "unpause", container], check=True, timeout=60)
            _wait_for_phoenix(phoenix)

        assert deleted[0] == 200, deleted
        assert (deleted[1]["status"], deleted[1]["deleted_schemas"]) == (
            "deleted",
            [f"provenance_{name}_{name}"],
        )
        cannot_list = [
            f"Cannot list the telemetry projects of deleted tenant {tenant} "
            "(ReadTimeout: timed out); the delete stays "
            "pending and its retry, or the next create of the tenant, deletes them"
        ]
        assert (
            _settled(
                lambda: [
                    record
                    for record in _records(runtime.log, TENANT_MANAGER_LOGGER, "ERROR")
                    if f" {tenant} " in record
                ],
                cannot_list,
            )
            == cannot_list
        )
        assert _pending(store, tenant).config_value == {"pending": True}
        assert _phoenix_names(phoenix) & set(_telemetry_projects(tenant)) == set(
            _telemetry_projects(tenant)
        )

        retried = _delete_tenant(runtime, second, tenant)

        assert retried[0] == 200, retried
        assert (retried[1]["status"], retried[1]["deleted_schemas"]) == (
            "deleted",
            [],
        )
        assert _phoenix_names(phoenix) & set(_telemetry_projects(tenant)) == set()
        assert _pending(store, tenant) is None


class TestSessionCloseAcrossWorkers:
    def test_a_session_close_is_swept_by_every_worker_of_every_replica(
        self, tmp_path, owned_redis, vespa_instance, semantic_embedder_env
    ):
        """Two runtimes of their own on one Redis, as two replicas are: no
        earlier request has warmed a memory manager on any of their workers,
        and a close on one replica is answered by all four workers."""
        session_id = f"sess-{uuid.uuid4().hex[:8]}"
        redis_url = owned_redis["url"]
        with (
            _runtime(
                tmp_path, redis_url, "replica_a", embedder_env=semantic_embedder_env
            ) as (process_a, log_a, port_a),
            _runtime(
                tmp_path, redis_url, "replica_b", embedder_env=semantic_embedder_env
            ) as (process_b, log_b, _),
        ):
            replica_a = SimpleNamespace(port=port_a, workers=_serving(process_a, log_a))
            replica_b_workers = _serving(process_b, log_b)
            pinned = _pinned(replica_a, 1)
            try:
                status, body = _request(
                    pinned[replica_a.workers[0]][0],
                    "POST",
                    f"/admin/sessions/{session_id}/close",
                )
            finally:
                _close(pinned)

        assert status == 200, body
        assert _worker_pids(body.pop("workers")) == sorted(
            replica_a.workers + replica_b_workers
        )
        assert body == {
            "status": "closed",
            "session_id": session_id,
            "per_tenant": {},
            "total_deleted": 0,
            "skipped_tenants": [],
        }


class TestProfileRecreateAcrossWorkers:
    def test_a_profile_deleted_on_one_worker_can_be_created_again_on_the_other(
        self, runtime
    ):
        """The other worker has just served the profile from its held config;
        the create's uniqueness check reads the store, so it is not refused."""
        tenant = _tenant("recreate")
        first, second = runtime.workers
        body = {
            "profile_name": "recreated_profile",
            "tenant_id": tenant,
            "type": "video",
            "schema_name": "video_embeddinggemma2_sv_chunk_30s",
            "embedding_model": "google/embeddinggemma-2",
            "embedding_type": "single_vector",
            "model_loader": "embeddinggemma2",
            "extra_config": {"default_ranking": "default"},
            "deploy_schema": False,
        }
        pinned = _pinned(runtime, 1)
        try:
            created = _request(pinned[first][0], "POST", "/admin/profiles", body)
            held = _request(
                pinned[second][0],
                "GET",
                f"/admin/profiles/recreated_profile?tenant_id={tenant}",
            )
            deleted = _request(
                pinned[first][0],
                "DELETE",
                f"/admin/profiles/recreated_profile?tenant_id={tenant}",
            )
            recreated = _request(pinned[second][0], "POST", "/admin/profiles", body)
            duplicate = _request(pinned[first][0], "POST", "/admin/profiles", body)
        finally:
            _close(pinned)

        assert (created[0], held[0], deleted[0]) == (201, 200, 200)
        assert held[1]["profile_name"] == "recreated_profile"
        assert recreated[0] == 201, recreated
        assert duplicate == (
            400,
            {
                "detail": {
                    "message": "Profile validation failed",
                    "errors": [
                        f"Profile 'recreated_profile' already exists for tenant "
                        f"'{tenant}'"
                    ],
                }
            },
        )


def _profile_body(tenant: str, name: str) -> dict:
    return {
        "profile_name": name,
        "tenant_id": tenant,
        "type": "video",
        "schema_name": "video_embeddinggemma2_sv_chunk_30s",
        "embedding_model": "google/embeddinggemma-2",
        "embedding_type": "single_vector",
        "model_loader": "embeddinggemma2",
        "extra_config": {"default_ranking": "default"},
        "deploy_schema": False,
    }


def _stored_profiles(store: VespaConfigStore, tenant: str) -> dict:
    stored = store.get_config(tenant, ConfigScope.BACKEND, "backend", "backend_config")
    return stored.config_value["profiles"]


class TestProfileWritesAcrossWorkers:
    """The other worker holds the tenant's backend config from before this
    worker's write; a profile update or delete there decides on the store."""

    def test_a_profile_created_on_one_worker_is_updated_on_the_other(
        self, runtime, store
    ):
        tenant = _tenant("update")
        first, second = runtime.workers
        pinned = _pinned(runtime, 1)
        try:
            held = _request(
                pinned[second][0], "GET", f"/admin/profiles?tenant_id={tenant}"
            )
            created = _request(
                pinned[first][0],
                "POST",
                "/admin/profiles",
                _profile_body(tenant, "updated_profile"),
            )
            updated = _request(
                pinned[second][0],
                "PUT",
                "/admin/profiles/updated_profile",
                {"tenant_id": tenant, "description": "set on the other worker"},
            )
        finally:
            _close(pinned)

        assert held == (200, {"profiles": [], "total_count": 0, "tenant_id": tenant})
        assert created[0] == 201, created
        assert updated == (
            200,
            {
                "profile_name": "updated_profile",
                "tenant_id": tenant,
                "updated_fields": ["description"],
                "version": created[1]["version"] + 1,
            },
        )
        assert (
            _stored_profiles(store, tenant)["updated_profile"]["description"]
            == "set on the other worker"
        )

    def test_a_profile_created_on_one_worker_is_deleted_on_the_other(
        self, runtime, store
    ):
        tenant = _tenant("delete")
        first, second = runtime.workers
        pinned = _pinned(runtime, 1)
        try:
            held = _request(
                pinned[second][0], "GET", f"/admin/profiles?tenant_id={tenant}"
            )
            created = _request(
                pinned[first][0],
                "POST",
                "/admin/profiles",
                _profile_body(tenant, "deleted_profile"),
            )
            deleted = _request(
                pinned[second][0],
                "DELETE",
                f"/admin/profiles/deleted_profile?tenant_id={tenant}",
            )
        finally:
            _close(pinned)

        assert held == (200, {"profiles": [], "total_count": 0, "tenant_id": tenant})
        assert created[0] == 201, created
        assert deleted[0] == 200, deleted
        assert (deleted[1]["profile_name"], deleted[1]["tenant_id"]) == (
            "deleted_profile",
            tenant,
        )
        assert deleted[1]["schema_deleted"] is False
        assert _stored_profiles(store, tenant) == {}

    def test_a_profile_deleted_on_one_worker_is_not_found_on_the_other(
        self, runtime, store
    ):
        tenant = _tenant("gone")
        first, second = runtime.workers
        pinned = _pinned(runtime, 1)
        missing = {"detail": f"Profile 'gone_profile' not found for tenant '{tenant}'"}
        try:
            created = _request(
                pinned[first][0],
                "POST",
                "/admin/profiles",
                _profile_body(tenant, "gone_profile"),
            )
            held = _request(
                pinned[second][0],
                "GET",
                f"/admin/profiles/gone_profile?tenant_id={tenant}",
            )
            deleted = _request(
                pinned[first][0],
                "DELETE",
                f"/admin/profiles/gone_profile?tenant_id={tenant}",
            )
            updated_after = _request(
                pinned[second][0],
                "PUT",
                "/admin/profiles/gone_profile",
                {"tenant_id": tenant, "description": "too late"},
            )
            deleted_after = _request(
                pinned[second][0],
                "DELETE",
                f"/admin/profiles/gone_profile?tenant_id={tenant}",
            )
        finally:
            _close(pinned)

        assert (created[0], held[0], deleted[0]) == (201, 200, 200)
        assert held[1]["profile_name"] == "gone_profile"
        assert updated_after == (404, missing)
        assert deleted_after == (404, missing)
        assert _stored_profiles(store, tenant) == {}

    def test_concurrent_updates_on_both_workers_after_a_create_take_consecutive_versions(
        self, runtime, store
    ):
        tenant = _tenant("versions")
        first, second = runtime.workers
        per_worker = 4
        readers = _pinned(runtime, 1)
        try:
            held = {
                pid: _request(
                    readers[pid][0], "GET", f"/admin/profiles?tenant_id={tenant}"
                )
                for pid in runtime.workers
            }
            created = _request(
                readers[first][0],
                "POST",
                "/admin/profiles",
                _profile_body(tenant, "contended_profile"),
            )
        finally:
            _close(readers)
        pinned = _pinned(runtime, per_worker)
        connections = [c for pid in runtime.workers for c in pinned[pid]]
        try:
            answers = _concurrently(
                [
                    lambda connection=connection, index=index: _request(
                        connection,
                        "PUT",
                        "/admin/profiles/contended_profile",
                        {"tenant_id": tenant, "description": f"writer {index}"},
                    )
                    for index, connection in enumerate(connections)
                ]
            )
        finally:
            _close(pinned)

        assert held == {
            pid: (200, {"profiles": [], "total_count": 0, "tenant_id": tenant})
            for pid in runtime.workers
        }
        assert created[0] == 201, created
        assert [status for status, _ in answers] == [200] * len(connections), answers
        assert sorted(body["version"] for _, body in answers) == list(
            range(created[1]["version"] + 1, created[1]["version"] + 1 + len(answers))
        )
        last = max(answers, key=lambda answer: answer[1]["version"])[1]
        stored = store.get_config(
            tenant, ConfigScope.BACKEND, "backend", "backend_config"
        )
        assert stored.version == last["version"]


def _served_strategies() -> list[str]:
    """The ranking strategies ``GET /search/strategies`` serves for a profile
    on the built-in video schema, from the schemas the runtime ships."""
    from pathlib import Path

    from cogniverse_vespa.ranking_strategy_extractor import (
        extract_all_ranking_strategies,
    )

    schemas = Path(__file__).resolve().parents[3] / "configs" / "schemas"
    return sorted(
        extract_all_ranking_strategies(schemas)["video_embeddinggemma2_sv_chunk_30s"]
    )


class TestProfileWritesReachEveryWorkersSearch:
    """Search resolves a tenant's profiles from the backend config its worker
    holds; a profile written on one worker is what the other worker's search
    resolves the moment the write returns."""

    def test_a_profile_created_on_one_worker_is_searchable_on_the_other_at_once(
        self, runtime
    ):
        tenant = _tenant("searchnew")
        first, second = runtime.workers
        path = f"/search/strategies?tenant_id={tenant}&profile=served_profile"
        pinned = _pinned(runtime, 1)
        try:
            before = _request(pinned[second][0], "GET", path)
            created = _request(
                pinned[first][0],
                "POST",
                "/admin/profiles",
                _profile_body(tenant, "served_profile"),
            )
            after = _request(pinned[second][0], "GET", path)
        finally:
            _close(pinned)

        strategies = _served_strategies()
        assert before[0] == 404, before
        assert created[0] == 201, created
        assert after == (
            200,
            {
                "tenant_id": tenant,
                "profile": "served_profile",
                "count": len(strategies),
                "strategies": strategies,
            },
        )

    def test_a_profile_deleted_on_one_worker_is_not_searchable_on_the_other(
        self, runtime
    ):
        tenant = _tenant("searchgone")
        first, second = runtime.workers
        path = f"/search/strategies?tenant_id={tenant}&profile=dropped_profile"
        pinned = _pinned(runtime, 1)
        try:
            created = _request(
                pinned[first][0],
                "POST",
                "/admin/profiles",
                _profile_body(tenant, "dropped_profile"),
            )
            held = _request(pinned[second][0], "GET", path)
            deleted = _request(
                pinned[first][0],
                "DELETE",
                f"/admin/profiles/dropped_profile?tenant_id={tenant}",
            )
            after = _request(pinned[second][0], "GET", path)
        finally:
            _close(pinned)

        assert (created[0], held[0], deleted[0]) == (201, 200, 200)
        assert held[1]["profile"] == "dropped_profile"
        assert after[0] == 404, after
        assert after[1]["detail"].startswith(
            "Profile 'dropped_profile' not found in backend.profiles. "
        )


_BACKEND_CONFIG = {
    "scope": "backend",
    "service": "backend",
    "config_key": "backend_config",
}


class TestConfigWritesReachEveryWorkersSearch:
    """A config restore or import is a write to the tenant's backend config
    like a profile write; the other worker's search resolves it the moment
    the write returns."""

    def test_a_backend_config_restored_on_one_worker_is_searchable_on_the_other(
        self, runtime
    ):
        tenant = _tenant("restore")
        first, second = runtime.workers
        path = f"/search/strategies?tenant_id={tenant}&profile=restored_profile"
        pinned = _pinned(runtime, 1)
        try:
            created = _request(
                pinned[first][0],
                "POST",
                "/admin/profiles",
                _profile_body(tenant, "restored_profile"),
            )
            deleted = _request(
                pinned[first][0],
                "DELETE",
                f"/admin/profiles/restored_profile?tenant_id={tenant}",
            )
            held = _request(pinned[second][0], "GET", path)
            restored = _request(
                pinned[first][0],
                "POST",
                "/admin/config/rollback",
                {
                    "tenant_id": tenant,
                    **_BACKEND_CONFIG,
                    "version": created[1]["version"],
                    "expected_version": created[1]["version"] + 1,
                },
            )
            after = _request(pinned[second][0], "GET", path)
        finally:
            _close(pinned)

        strategies = _served_strategies()
        assert (created[0], deleted[0], held[0]) == (201, 200, 404)
        assert restored[0] == 200, restored
        assert restored[1]["version"] == created[1]["version"] + 2
        assert after == (
            200,
            {
                "tenant_id": tenant,
                "profile": "restored_profile",
                "count": len(strategies),
                "strategies": strategies,
            },
        )

    def test_a_backend_config_imported_on_one_worker_is_searchable_on_the_other(
        self, runtime
    ):
        source, target = _tenant("exported"), _tenant("imported")
        first, second = runtime.workers
        path = f"/search/strategies?tenant_id={target}&profile=imported_profile"
        pinned = _pinned(runtime, 1)
        try:
            created = _request(
                pinned[first][0],
                "POST",
                "/admin/profiles",
                _profile_body(source, "imported_profile"),
            )
            exported = _request(
                pinned[first][0], "GET", f"/admin/config/export?tenant_id={source}"
            )
            held = _request(pinned[second][0], "GET", path)
            imported = _request(
                pinned[first][0],
                "POST",
                "/admin/config/import",
                {"tenant_id": target, "configs": exported[1]},
            )
            after = _request(pinned[second][0], "GET", path)
        finally:
            _close(pinned)

        strategies = _served_strategies()
        assert (created[0], exported[0], held[0]) == (201, 200, 404)
        assert imported == (200, {"tenant_id": target, "imported": 1})
        assert after == (
            200,
            {
                "tenant_id": target,
                "profile": "imported_profile",
                "count": len(strategies),
                "strategies": strategies,
            },
        )


def _listed(answer: tuple[int, dict]) -> tuple[int, list[str]]:
    status, body = answer
    return status, sorted(summary["profile_name"] for summary in body["profiles"])


class TestProfileReadsAcrossWorkers:
    """Each worker has listed and read the tenant's profiles, so it holds the
    backend config from before another worker's write; its admin list and get
    answer what the store holds the moment that write returns."""

    def test_a_profile_written_on_one_worker_is_listed_and_read_on_the_other(
        self, runtime, store
    ):
        tenant = _tenant("reads")
        first, second = runtime.workers
        listing = f"/admin/profiles?tenant_id={tenant}"
        detail = f"/admin/profiles/read_profile?tenant_id={tenant}"
        missing = {"detail": f"Profile 'read_profile' not found for tenant '{tenant}'"}
        pinned = _pinned(runtime, 1)
        try:
            held_list = _request(pinned[second][0], "GET", listing)
            held_get = _request(pinned[second][0], "GET", detail)
            created = _request(
                pinned[first][0],
                "POST",
                "/admin/profiles",
                _profile_body(tenant, "read_profile"),
            )
            list_after_create = _request(pinned[second][0], "GET", listing)
            get_after_create = _request(pinned[second][0], "GET", detail)
            updated = _request(
                pinned[first][0],
                "PUT",
                "/admin/profiles/read_profile",
                {"tenant_id": tenant, "description": "set on the first worker"},
            )
            get_after_update = _request(pinned[second][0], "GET", detail)
            deleted = _request(pinned[first][0], "DELETE", detail)
            list_after_delete = _request(pinned[second][0], "GET", listing)
            get_after_delete = _request(pinned[second][0], "GET", detail)
        finally:
            _close(pinned)

        assert held_list == (
            200,
            {"profiles": [], "total_count": 0, "tenant_id": tenant},
        )
        assert held_get == (404, missing)
        assert (created[0], updated[0], deleted[0]) == (201, 200, 200)
        assert _listed(list_after_create) == (200, ["read_profile"])
        assert get_after_create[0] == 200, get_after_create
        assert (
            get_after_create[1]["profile_name"],
            get_after_create[1]["version"],
        ) == ("read_profile", created[1]["version"])
        assert get_after_update[0] == 200, get_after_update
        assert (
            get_after_update[1]["description"],
            get_after_update[1]["version"],
        ) == ("set on the first worker", updated[1]["version"])
        assert list_after_delete == (
            200,
            {"profiles": [], "total_count": 0, "tenant_id": tenant},
        )
        assert get_after_delete == (404, missing)
        assert _stored_profiles(store, tenant) == {}

    def test_concurrent_writes_on_both_workers_are_listed_by_every_worker(
        self, runtime, store
    ):
        tenant = _tenant("readsall")
        per_worker = 3
        listing = f"/admin/profiles?tenant_id={tenant}"
        readers = _pinned(runtime, 1)
        try:
            held = {
                pid: _request(readers[pid][0], "GET", listing)
                for pid in runtime.workers
            }
        finally:
            _close(readers)
        names = [
            f"concurrent_{worker}_{index}"
            for worker in range(len(runtime.workers))
            for index in range(per_worker)
        ]
        pinned = _pinned(runtime, per_worker)
        connections = [c for pid in runtime.workers for c in pinned[pid]]
        try:
            created = _concurrently(
                [
                    lambda connection=connection, name=name: _request(
                        connection,
                        "POST",
                        "/admin/profiles",
                        _profile_body(tenant, name),
                    )
                    for connection, name in zip(connections, names)
                ]
            )
            listed_after_create = {
                pid: _listed(_request(pinned[pid][0], "GET", listing))
                for pid in runtime.workers
            }
            deleted = _concurrently(
                [
                    lambda connection=connection, name=name: _request(
                        connection,
                        "DELETE",
                        f"/admin/profiles/{name}?tenant_id={tenant}",
                    )
                    for connection, name in zip(connections, names[::2])
                ]
            )
            listed_after_delete = {
                pid: _listed(_request(pinned[pid][0], "GET", listing))
                for pid in runtime.workers
            }
        finally:
            _close(pinned)

        assert held == {
            pid: (200, {"profiles": [], "total_count": 0, "tenant_id": tenant})
            for pid in runtime.workers
        }
        assert [status for status, _ in created] == [201] * len(names), created
        assert listed_after_create == {
            pid: (200, sorted(names)) for pid in runtime.workers
        }
        assert [status for status, _ in deleted] == [200] * len(names[::2]), deleted
        assert listed_after_delete == {
            pid: (200, sorted(names[1::2])) for pid in runtime.workers
        }
        assert sorted(_stored_profiles(store, tenant)) == sorted(names[1::2])
