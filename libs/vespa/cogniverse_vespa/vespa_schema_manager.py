import logging
import re
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional
from xml.etree import ElementTree

from vespa.configuration.services import (
    container,
    content,
    document,
    document_api,
    document_processing,
    documents,
    node,
    nodes,
    redundancy,
    search,
    services,
)
from vespa.configuration.vt import VT
from vespa.package import ApplicationPackage, ServicesConfiguration

# Intra-process lock serialising prepare+activate so threads in the same
# Python process don't race each other's deploys. It does NOT make a deploy
# cluster-safe, and neither does the retry-on-409 loop: a deploy replaces the
# WHOLE application, so a retry that reposts a package built before a peer's
# activation removes that peer's schema and its documents. Cross-process and
# cross-pod safety comes from ``VespaSchemaManager.deployment_lease`` plus the
# per-attempt package rebuild in ``_deploy_package``.
_DEPLOY_LOCK = threading.Lock()

# Depth of the deployment lease this thread already holds, so a nested deploy
# reuses it instead of deadlocking against itself.
_DEPLOY_LEASE_STATE = threading.local()

# (connect, read) for the app-package deploy POSTs. Without an explicit
# timeout a stalled config server blocks the call forever — inside
# _DEPLOY_LOCK that wedges every deploy in the process.
DEPLOY_REQUEST_TIMEOUT_S = (10, 300)

# How long a schema removal waits for every service, the content nodes among
# them, to run the generation that removed it.
REMOVAL_CONVERGENCE_TIMEOUT_S = 120.0

# Age bound on unflushed proton data, hence on every DocumentDB's retained
# transaction log (Vespa default 111600s).
FLUSH_COMPONENT_MAXAGE_S = 1800

# Fraction of the content node's disk at which the cluster controller blocks
# feeding (Vespa default 0.8).
FEED_BLOCK_DISK_LIMIT = 0.90

# Fraction of the content node's memory at which the cluster controller blocks
# feeding (Vespa default 0.8). Proton measures only itself against the whole
# pod limit, which it shares with the container, config server and the other
# Vespa services; the chart sizes the pod so their share fits above this.
FEED_BLOCK_MEMORY_LIMIT = 0.65

_DISK_LIMIT_PATH = ("tuning", "resource_limits", "disk")
_MEMORY_LIMIT_PATH = ("tuning", "resource_limits", "memory")


_FLUSH_MAXAGE_PATH = (
    "engine",
    "proton",
    "tuning",
    "searchnode",
    "flushstrategy",
    "native",
    "component",
    "maxage",
)


def _child(parent: VT, tag: str) -> VT:
    for child in parent.children:
        if isinstance(child, VT) and child.tag == tag:
            return child
    child = VT(tag, ())
    parent.children = parent.children + (child,)
    return child


def build_services_config(app_package: ApplicationPackage) -> ServicesConfiguration:
    """services.xml for ``app_package`` with the feed-block disk and memory
    limits and the proton flush bound set.

    A package without ``services_config`` gets pyvespa's default layout; one
    that already carries a services tree keeps it, including a disk or
    memory limit it declares, and gains the flush bound.
    """
    if app_package.services_config is None:
        root = services(
            container(
                search(),
                document_api(),
                document_processing(),
                id=f"{app_package.name}_container",
                version="1.0",
            ),
            content(
                redundancy("1"),
                documents(
                    *[
                        document(type=schema.name, mode="index")
                        for schema in app_package.schemas
                    ]
                ),
                nodes(node(distribution_key="0", hostalias="node1")),
                id=f"{app_package.name}_content",
                version="1.0",
            ),
            version="1.0",
        )
    else:
        root = app_package.services_config.services_config
    content_tags = [
        child
        for child in root.children
        if isinstance(child, VT) and child.tag == "content"
    ]
    if len(content_tags) != 1:
        raise ValueError(
            f"services.xml for {app_package.name} must declare exactly one "
            f"content cluster, found {len(content_tags)}"
        )
    for path, limit in (
        (_DISK_LIMIT_PATH, FEED_BLOCK_DISK_LIMIT),
        (_MEMORY_LIMIT_PATH, FEED_BLOCK_MEMORY_LIMIT),
    ):
        limit_tag = content_tags[0]
        for tag in path:
            limit_tag = _child(limit_tag, tag)
        if not limit_tag.children:
            limit_tag.children = (f"{limit:.2f}",)
    maxage_tag = content_tags[0]
    for tag in _FLUSH_MAXAGE_PATH:
        maxage_tag = _child(maxage_tag, tag)
    maxage_tag.children = (str(FLUSH_COMPONENT_MAXAGE_S),)
    return ServicesConfiguration(
        application_name=app_package.name, services_config=root
    )


def services_tuning_current(services_xml: str) -> bool:
    """Whether a deployed services.xml carries the content-cluster tuning
    ``build_services_config`` sets."""
    content_cluster = ElementTree.fromstring(services_xml).find("content")
    if content_cluster is None:
        return False
    expected = {
        _DISK_LIMIT_PATH: f"{FEED_BLOCK_DISK_LIMIT:.2f}",
        _MEMORY_LIMIT_PATH: f"{FEED_BLOCK_MEMORY_LIMIT:.2f}",
        _FLUSH_MAXAGE_PATH: str(FLUSH_COMPONENT_MAXAGE_S),
    }
    return all(
        content_cluster.findtext("/".join(tag.replace("_", "-") for tag in path))
        == value
        for path, value in expected.items()
    )


# Float MaxSim per query token over the in-code image schema's patches.
_IMAGE_MAX_SIM = (
    "reduce(sum(query(qt) * cell_cast(attribute(colpali_embedding), float), v), "
    "max, patch)"
)


def _angular_closeness(query: str, field: str, dim: str) -> str:
    """``closeness(field, <field>)`` under the angular metric, computed from
    the attribute, so it also scores documents that no nearestNeighbor term
    retrieved."""
    cosine = (
        f"sum(query({query}) * attribute({field}), {dim}) / "
        f"sqrt(sum(query({query}) * query({query}), {dim}) * "
        f"sum(attribute({field}) * attribute({field}), {dim}))"
    )
    return f"1 / (1 + acos(min(1, max(-1, {cosine}))))"


class VespaSchemaManager:
    """Deploy and manage Vespa schemas, including per-tenant lifecycle."""

    def __init__(
        self,
        backend_endpoint: str,
        backend_port: int,
        schema_loader=None,
        schema_registry=None,
    ):
        """
        Initialize schema manager.

        Args:
            backend_endpoint: Backend endpoint URL (REQUIRED)
            backend_port: Backend port number (REQUIRED)
            schema_loader: Accepted for call-site compatibility but unused;
                schema operations resolve through schema_registry.
            schema_registry: SchemaRegistry instance (needed for tenant schema operations)

        Raises:
            ValueError: If required parameters are None
        """
        if backend_endpoint is None:
            raise ValueError("backend_endpoint is required")
        if backend_port is None:
            raise ValueError("backend_port is required")

        self.backend_endpoint = backend_endpoint
        self.backend_port = backend_port
        self._schema_registry = schema_registry
        self._logger = logging.getLogger(self.__class__.__name__)

    def upload_content_type_schemas(
        self, app_name: str = "contenttypes", schemas: list = None
    ) -> None:
        """
        Upload multiple content type schemas together in one application package.

        This avoids schema removal errors when deploying multiple schemas.

        Args:
            app_name: Name of the application
            schemas: List of schema names to deploy. Defaults to all content types
        """
        if schemas is None:
            schemas = [
                "image_content",
                "audio_content",
                "document_visual",
                "document_text",
            ]

        try:
            from vespa.package import (
                ApplicationPackage,
                Document,
                Field,
                Function,
                RankProfile,
                Schema,
            )

            schema_objects = []

            # Build image_content schema
            if "image_content" in schemas:
                image_content_schema = Schema(
                    name="image_content",
                    document=Document(
                        fields=[
                            Field(
                                name="image_id",
                                type="string",
                                indexing=["summary", "attribute"],
                                attribute=["fast-search"],
                            ),
                            Field(
                                name="image_title",
                                type="string",
                                indexing=["summary", "index"],
                                index="enable-bm25",
                            ),
                            Field(
                                name="source_url",
                                type="string",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="creation_timestamp",
                                type="long",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="image_description",
                                type="string",
                                indexing=["summary", "index"],
                                index="enable-bm25",
                            ),
                            Field(
                                name="detected_objects",
                                type="array<string>",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="detected_scenes",
                                type="array<string>",
                                indexing=["summary", "attribute"],
                            ),
                            # ColPali multi-vector embedding, mapped per patch
                            # as in configs/schemas/image_colpali_mv_schema.json.
                            Field(
                                name="colpali_embedding",
                                type="tensor<bfloat16>(patch{}, v[320])",
                                indexing=["attribute"],
                            ),
                        ]
                    ),
                    rank_profiles=[
                        RankProfile(
                            name="colpali_similarity",
                            inputs=[
                                ("query(qt)", "tensor<float>(querytoken{}, v[320])")
                            ],
                            first_phase=f"sum({_IMAGE_MAX_SIM}, querytoken)",
                        ),
                        RankProfile(
                            name="hybrid_image",
                            inputs=[
                                ("query(qt)", "tensor<float>(querytoken{}, v[320])")
                            ],
                            functions=[
                                Function(
                                    name="visual_sim",
                                    expression=f"reduce({_IMAGE_MAX_SIM}, avg, querytoken)",
                                ),
                                Function(
                                    name="text_sim",
                                    expression="nativeRank(image_description)",
                                ),
                            ],
                            first_phase="visual_sim + text_sim",
                        ),
                    ],
                )
                schema_objects.append(image_content_schema)

            # Build audio_content schema
            if "audio_content" in schemas:
                audio_content_schema = Schema(
                    name="audio_content",
                    document=Document(
                        fields=[
                            Field(
                                name="audio_id",
                                type="string",
                                indexing=["summary", "attribute"],
                                attribute=["fast-search"],
                            ),
                            Field(
                                name="audio_title",
                                type="string",
                                indexing=["summary", "index"],
                                index="enable-bm25",
                            ),
                            Field(
                                name="source_url",
                                type="string",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="duration",
                                type="double",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="transcript",
                                type="string",
                                indexing=["summary", "index"],
                                index="enable-bm25",
                            ),
                            Field(
                                name="speaker_labels",
                                type="array<string>",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="detected_events",
                                type="array<string>",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="language",
                                type="string",
                                indexing=["summary", "attribute"],
                            ),
                            # Acoustic embeddings (512 dims)
                            Field(
                                name="audio_embedding",
                                type="tensor<float>(d[512])",
                                indexing=["attribute", "index"],
                                attribute=["distance-metric:angular"],
                            ),
                            # Transcript semantic embeddings (768 dims)
                            Field(
                                name="semantic_embedding",
                                type="tensor<float>(d[768])",
                                indexing=["attribute", "index"],
                                attribute=["distance-metric:angular"],
                            ),
                        ]
                    ),
                    rank_profiles=[
                        # Acoustic similarity search
                        RankProfile(
                            name="acoustic_similarity",
                            inputs=[("query(q)", "tensor<float>(d[512])")],
                            first_phase="closeness(field, audio_embedding)",
                        ),
                        # Transcript BM25 search
                        RankProfile(
                            name="transcript_search", first_phase="bm25(transcript)"
                        ),
                        # Hybrid: text matches by semantic similarity plus text
                        RankProfile(
                            name="hybrid_audio",
                            inputs=[("query(q)", "tensor<float>(d[768])")],
                            functions=[
                                Function(
                                    name="semantic_sim",
                                    expression=_angular_closeness(
                                        "q", "semantic_embedding", "d"
                                    ),
                                ),
                                Function(
                                    name="text_sim", expression="nativeRank(transcript)"
                                ),
                            ],
                            first_phase="semantic_sim + text_sim",
                        ),
                    ],
                )
                schema_objects.append(audio_content_schema)

            # Build document_visual schema (ColPali page-as-image)
            if "document_visual" in schemas:
                document_visual_schema = Schema(
                    name="document_visual",
                    document=Document(
                        fields=[
                            Field(
                                name="document_id",
                                type="string",
                                indexing=["summary", "attribute"],
                                attribute=["fast-search"],
                            ),
                            Field(
                                name="document_title",
                                type="string",
                                indexing=["summary", "index"],
                                index="enable-bm25",
                            ),
                            Field(
                                name="document_type",
                                type="string",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="page_number",
                                type="int",
                                indexing=["summary", "attribute"],
                                attribute=["fast-search"],
                            ),
                            Field(
                                name="page_count",
                                type="int",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="document_path",
                                type="string",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="creation_timestamp",
                                type="long",
                                indexing=["summary", "attribute"],
                            ),
                            # ColPali multi-vector page embeddings, mapped per-token
                            # form matching configs/schemas/document_visual_schema.json.
                            Field(
                                name="colpali_embedding",
                                type="tensor<bfloat16>(patch{}, v[320])",
                                indexing=["attribute"],
                            ),
                            Field(
                                name="colpali_embedding_binary",
                                type="tensor<int8>(patch{}, v[40])",
                                indexing=["attribute", "index"],
                            ),
                        ]
                    ),
                    rank_profiles=[
                        RankProfile(
                            name="float_float",
                            inputs=[
                                ("query(qt)", "tensor<float>(querytoken{}, v[320])")
                            ],
                            first_phase="sum(reduce(sum(query(qt) * cell_cast(attribute(colpali_embedding), float), v), max, patch), querytoken)",
                        ),
                        RankProfile(
                            name="hybrid_float_bm25",
                            inputs=[
                                ("query(qt)", "tensor<float>(querytoken{}, v[320])")
                            ],
                            functions=[
                                Function(
                                    name="visual_sim_float",
                                    expression="reduce(reduce(sum(query(qt) * cell_cast(attribute(colpali_embedding), float), v), max, patch), avg, querytoken)",
                                ),
                                Function(
                                    name="text_sim",
                                    expression="nativeRank(document_title)",
                                ),
                            ],
                            first_phase="visual_sim_float + text_sim",
                        ),
                    ],
                )
                schema_objects.append(document_visual_schema)

            # Build document_text schema (traditional text extraction)
            if "document_text" in schemas:
                document_text_schema = Schema(
                    name="document_text",
                    document=Document(
                        fields=[
                            Field(
                                name="document_id",
                                type="string",
                                indexing=["summary", "attribute"],
                                attribute=["fast-search"],
                            ),
                            Field(
                                name="document_title",
                                type="string",
                                indexing=["summary", "index"],
                                index="enable-bm25",
                            ),
                            Field(
                                name="document_type",
                                type="string",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="page_count",
                                type="int",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="source_url",
                                type="string",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="creation_timestamp",
                                type="long",
                                indexing=["summary", "attribute"],
                            ),
                            # Extracted text content
                            Field(
                                name="full_text",
                                type="string",
                                indexing=["summary", "index"],
                                index="enable-bm25",
                            ),
                            Field(
                                name="section_headings",
                                type="array<string>",
                                indexing=["summary", "attribute"],
                            ),
                            Field(
                                name="key_entities",
                                type="array<string>",
                                indexing=["summary", "attribute"],
                            ),
                            # Dense semantic embeddings (768 dims from sentence-transformers)
                            Field(
                                name="document_embedding",
                                type="tensor<float>(d[768])",
                                indexing=["attribute", "index"],
                                attribute=["distance-metric:angular"],
                            ),
                        ]
                    ),
                    rank_profiles=[
                        # Pure BM25 keyword search
                        RankProfile(
                            name="bm25",
                            first_phase="bm25(document_title) + bm25(full_text)",
                        ),
                        # Pure semantic search
                        RankProfile(
                            name="semantic",
                            inputs=[("query(q)", "tensor<float>(d[768])")],
                            first_phase="closeness(field, document_embedding)",
                        ),
                        # Hybrid: text matches by semantic similarity plus text
                        RankProfile(
                            name="hybrid_bm25_semantic",
                            inputs=[("query(q)", "tensor<float>(d[768])")],
                            functions=[
                                Function(
                                    name="semantic_sim",
                                    expression=_angular_closeness(
                                        "q", "document_embedding", "d"
                                    ),
                                ),
                                Function(
                                    name="text_sim", expression="nativeRank(full_text)"
                                ),
                            ],
                            first_phase="semantic_sim + text_sim",
                        ),
                    ],
                )
                schema_objects.append(document_text_schema)

            # Deploy all schemas together
            self._deploy_package(
                lambda: ApplicationPackage(name=app_name, schema=schema_objects)
            )

            self._logger.info(f"Successfully uploaded content type schemas: {schemas}")

        except Exception as e:
            self._logger.error(f"Failed to upload content type schemas: {str(e)}")
            raise

    @staticmethod
    def _fence_tombstones(lease, still_registered, earlier_failures=()) -> None:
        """Refuse a registry tombstone once the deployment lease is lost.

        The schemas are already gone from Vespa by then while their registry
        rows remain, so the refusal names them for the operator to finish —
        including any whose tombstone already failed earlier in the same
        loop, with that failure.
        """
        if lease is None:
            return
        from cogniverse_core.registries.schema_deploy_lease import (
            DeploymentLeaseLost,
        )

        try:
            lease.ensure_owned()
        except DeploymentLeaseLost as exc:
            failed_names = [name for name, _ in earlier_failures]
            exc.add_note(
                f"Removed from Vespa but still registered: "
                f"{sorted([*failed_names, *still_registered])}. Re-run the delete "
                f"to tombstone them."
            )
            if earlier_failures:
                exc.add_note(
                    "Earlier tombstone failures: "
                    + "; ".join(
                        f"{name}: {error!r}" for name, error in earlier_failures
                    )
                )
            raise

    @contextmanager
    def deployment_lease(self):
        """Hold the cross-process lease on the Vespa application package.

        A prepare-and-activate replaces the whole application, so every
        enumeration the package is built from must be read inside this lease
        and the package must be posted inside it too. Reentrant: a nested
        deploy reuses the lease this thread already holds. Yields ``None``
        and warns when no schema registry is wired — the single-owner
        bootstrap case, which has no config store to contend through.
        """
        from cogniverse_core.registries.schema_registry import SchemaRegistry

        if getattr(_DEPLOY_LEASE_STATE, "depth", 0):
            yield _DEPLOY_LEASE_STATE.lease
            return
        if self._schema_registry is None:
            lease = None
            self._logger.warning(
                "Replacing the Vespa application package without the deployment "
                "lease: no schema registry is wired, so there is no config store "
                "to contend through. Only the fresh-install bootstrap, which runs "
                "before any application exists, may deploy this way."
            )
        else:
            lease = self._schema_registry.deployment_lease(heartbeat=True)
        with SchemaRegistry._deploy_lock:
            if lease is not None:
                lease.acquire()
            _DEPLOY_LEASE_STATE.depth = 1
            _DEPLOY_LEASE_STATE.lease = lease
            try:
                yield lease
            finally:
                _DEPLOY_LEASE_STATE.depth = 0
                _DEPLOY_LEASE_STATE.lease = None
                if lease is not None:
                    lease.release()

    def _post_package(self, tenant_url: str, app_zip: bytes, fence=None):
        """Create, prepare and activate one application session.

        Split rather than posted to ``prepareandactivate`` so the activation
        is fenced: the config server activates a session only while the
        generation it was created from is still active, and answers 409
        ACTIVATION_CONFLICT once a successor has activated. ``fence`` runs
        immediately before the prepare and again before the activate, and
        raises to abandon a session this deployer no longer owns, so a holder
        that lost its lease either refuses itself or is refused by the config
        server. Returns the response of the first step that did not answer
        200.
        """
        import requests

        with _DEPLOY_LOCK:
            created = requests.post(
                f"{tenant_url}/session",
                headers={"Content-Type": "application/zip"},
                data=app_zip,
                verify=False,
                timeout=DEPLOY_REQUEST_TIMEOUT_S,
            )
            if created.status_code != 200:
                return created
            session_id = created.json()["session-id"]
            if fence is not None:
                fence()
            prepared = requests.put(
                f"{tenant_url}/session/{session_id}/prepared",
                verify=False,
                timeout=DEPLOY_REQUEST_TIMEOUT_S,
            )
            if prepared.status_code != 200:
                return prepared
            if fence is not None:
                fence()
            return requests.put(
                f"{tenant_url}/session/{session_id}/active",
                verify=False,
                timeout=DEPLOY_REQUEST_TIMEOUT_S,
            )

    def _deploy_package(
        self,
        build_package,
        allow_field_type_change: bool = False,
        allow_schema_removal: bool = False,
    ) -> None:
        """Replace the Vespa application with a freshly built package.

        Args:
            build_package: Zero-argument callable returning the
                ApplicationPackage to post. It is called again before every
                attempt, inside the deployment lease, so the survivor set the
                package carries is the one Vespa holds at that moment.
            allow_field_type_change: If True, adds validation override for field type changes
            allow_schema_removal: If True, adds validation override for content type removal
        """
        import json
        from datetime import datetime, timedelta

        from vespa.package import Validation, ValidationID

        # Remove any existing port from endpoint
        base_url = re.sub(r":\d+$", "", self.backend_endpoint)
        tenant_url = f"{base_url}:{self.backend_port}/application/v2/tenant/default"

        try:
            with self.deployment_lease() as lease:
                # Retry on any 409 from prepareandactivate. Vespa's session
                # pipeline returns 409 for several distinct conditions —
                # ACTIVATION_CONFLICT (activate stage), session-busy (prepare
                # stage), and others — so matching on the status code rather
                # than a specific message catches every cross-process race.
                backoff = 0.5
                max_attempts = 5
                response = None
                for attempt in range(max_attempts):
                    app_package = build_package()

                    # Add validation overrides if requested
                    if allow_field_type_change or allow_schema_removal:
                        until_date = (datetime.now() + timedelta(days=14)).strftime(
                            "%Y-%m-%d"
                        )
                        if app_package.validations is None:
                            app_package.validations = []

                        if allow_field_type_change:
                            app_package.validations.append(
                                Validation(
                                    validation_id=ValidationID.fieldTypeChange,
                                    until=until_date,
                                    comment="Allow field type changes for schema updates",
                                )
                            )

                        if allow_schema_removal:
                            app_package.validations.append(
                                Validation(
                                    validation_id=ValidationID.contentTypeRemoval,
                                    until=until_date,
                                    comment="Allow schema removal during tenant deletion",
                                )
                            )

                    app_package.services_config = build_services_config(app_package)
                    # Materialise the zip as bytes: to_zip() returns a BytesIO that
                    # requests reads to EOF, so a retry would post an empty body.
                    app_zip = app_package.to_zip().getvalue()
                    if lease is not None:
                        # Refuse before uploading anything once the lease has
                        # moved; the same check runs again as the fence before
                        # the prepare and the activate.
                        lease.ensure_owned()
                    response = self._post_package(
                        tenant_url,
                        app_zip,
                        fence=None if lease is None else lease.ensure_owned,
                    )
                    if response.status_code == 200:
                        break
                    if response.status_code != 409 or attempt == max_attempts - 1:
                        break
                    body_text = response.content.decode("utf-8", errors="replace")
                    self._logger.warning(
                        f"Vespa deploy 409 on attempt {attempt + 1}/{max_attempts}; "
                        f"rebuilding the package and retrying after {backoff:.1f}s. "
                        f"Body: {body_text[:200]}"
                    )
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 4.0)

                if response is not None and response.status_code == 200:
                    self._logger.info("Successfully deployed application package")
                    if allow_schema_removal:
                        # Still under the lease, so no deploy that re-adds a
                        # removed schema can activate before every content node
                        # has dropped its documents.
                        self._wait_until_removal_applied()
                else:
                    status = (
                        response.status_code if response is not None else "no-response"
                    )
                    error_msg = f"Deployment failed with status {status}"
                    if response is not None:
                        try:
                            error_detail = json.loads(response.content.decode("utf-8"))
                            error_msg += f": {error_detail}"
                        except Exception:
                            error_msg += f": {response.content.decode('utf-8')}"

                    raise RuntimeError(error_msg)

        except Exception as e:
            self._logger.error(f"Failed to deploy package: {str(e)}")
            raise

    def _wait_until_removal_applied(
        self, timeout: float = REMOVAL_CONVERGENCE_TIMEOUT_S
    ) -> None:
        """Block until every service runs the generation just activated.

        A content node drops a removed document type's documents only when it
        applies a generation without the type. If a later generation re-adds
        the type before the node has applied the removal, the node can go
        straight to the later one and keep serving the removed documents
        under the re-added schema. So a removal returns only once the
        config server's ``serviceconverge`` reports every service at the
        activated generation. Raises ``RuntimeError`` naming the services
        still behind when ``timeout`` passes.
        """
        import requests

        base_url = re.sub(r":\d+$", "", self.backend_endpoint)
        converge_url = (
            f"{base_url}:{self.backend_port}/application/v2/tenant/default/"
            "application/default/environment/prod/region/default/instance/"
            "default/serviceconverge"
        )
        deadline = time.monotonic() + timeout
        wanted = None
        failure = "serviceconverge was never queried"
        with requests.Session() as session:
            while True:
                budget = deadline - time.monotonic()
                if budget <= 0:
                    raise RuntimeError(
                        f"Schema removal not applied by every service after "
                        f"{timeout:.0f}s: {failure}"
                    )
                try:
                    # Each request ends by the deadline, so the wait as a
                    # whole never outlasts ``timeout``.
                    response = session.get(
                        converge_url,
                        params={"timeout": str(max(1, int(min(4.0, budget))))},
                        timeout=min(5.0, budget),
                    )
                except requests.RequestException as exc:
                    failure = f"serviceconverge request failed: {exc}"
                else:
                    if response.status_code != 200:
                        failure = (
                            f"serviceconverge returned HTTP {response.status_code}"
                        )
                    else:
                        body = response.json()
                        if wanted is None:
                            wanted = body.get("wantedGeneration")
                        services = body.get("services", [])
                        lagging = sorted(
                            f"{service.get('type')}={service.get('currentGeneration')}"
                            for service in services
                            if not isinstance(service.get("currentGeneration"), int)
                            or not isinstance(wanted, int)
                            or service["currentGeneration"] < wanted
                        )
                        if services and not lagging:
                            self._logger.info(
                                "Schema removal applied: every service runs "
                                "generation %s",
                                wanted,
                            )
                            return
                        failure = (
                            f"services behind generation {wanted}: {lagging}"
                            if services
                            else "serviceconverge listed no services"
                        )
                time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))

    def _get_existing_tenant_schemas(self):
        """
        Get existing tenant schemas from SchemaRegistry to preserve during metadata deployment.

        This method queries SchemaRegistry for all deployed tenant schemas and converts them
        to pyvespa Schema objects. This prevents Vespa schema-removal errors when deploying
        metadata schemas after tenant schemas already exist.

        Returns:
            List of pyvespa Schema objects for currently deployed tenant schemas.
            Returns empty list if SchemaRegistry not available or no schemas exist.
        """
        if not self._schema_registry:
            # No SchemaRegistry available (e.g., tests without DI)
            # Safe to return empty - metadata schemas can be deployed alone
            self._logger.warning(
                "⚠️  SchemaRegistry not injected, deploying metadata schemas only"
            )
            return []

        try:
            deployed_schemas = self._schema_registry._get_all_schemas(strict=True)
            self._logger.warning(
                f"🔍 SchemaRegistry._get_all_schemas() returned {len(deployed_schemas) if deployed_schemas else 0} schemas"
            )

            if not deployed_schemas:
                self._logger.warning(
                    "⚠️  No tenant schemas in registry, deploying metadata schemas only"
                )
                return []

            # Convert SchemaInfo objects to pyvespa Schema objects
            import json

            from cogniverse_vespa.json_schema_parser import JsonSchemaParser

            parser = JsonSchemaParser()
            pyvespa_schemas = []

            for schema_info in deployed_schemas:
                self._logger.warning(
                    f"🔄 Converting schema: {schema_info.full_schema_name}"
                )
                try:
                    # Parse schema definition JSON to pyvespa Schema
                    # schema_definition might be a string or already a dict
                    if isinstance(schema_info.schema_definition, str):
                        if (
                            not schema_info.schema_definition
                            or schema_info.schema_definition.strip() == ""
                        ):
                            # A schema absent from the package is a schema the
                            # deploy would DROP (with its documents) — an
                            # unbuildable entry must abort, never be skipped.
                            raise RuntimeError(
                                f"Registry entry for {schema_info.full_schema_name} "
                                "has an empty schema definition; cannot rebuild it "
                                "for the deployment package"
                            )
                        schema_json = json.loads(schema_info.schema_definition)
                    else:
                        schema_json = schema_info.schema_definition

                    schema_obj = parser.parse_schema(schema_json)
                    pyvespa_schemas.append(schema_obj)
                    self._logger.warning(
                        f"✅ Preserving tenant schema: {schema_info.full_schema_name}"
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Cannot rebuild schema {schema_info.full_schema_name} for "
                        f"the deployment package: {e}. A deploy without it would "
                        "drop the schema and its documents from Vespa."
                    ) from e

            self._logger.warning(
                f"✅ Found {len(pyvespa_schemas)} tenant schemas to preserve"
            )
            return pyvespa_schemas

        except Exception as e:
            raise RuntimeError(
                f"Failed to retrieve tenant schemas from SchemaRegistry: {e}. "
                f"Cannot safely deploy metadata schemas without the full schema list — "
                f"proceeding would wipe all existing tenant schemas from Vespa."
            ) from e

    @staticmethod
    def _parse_definition(definition):
        import json

        from cogniverse_vespa.json_schema_parser import JsonSchemaParser

        if isinstance(definition, str):
            definition = json.loads(definition)
        return JsonSchemaParser().parse_schema(definition)

    def reconstruct_unknown_schemas(
        self,
        deployed: List[str],
        *,
        known: set,
        registry_schemas: Optional[List[Any]] = None,
    ) -> List[Any]:
        """Rebuild every live schema outside ``known`` so a package can carry it.

        A live schema is rebuilt from its registry row (``registry_schemas``,
        which may include registrations recovery just completed) or, for an
        activation another process has not registered yet, from its
        deployment intent. Intents inside their grace whose schema is not live
        yet are rebuilt too: their activation is imminent and a package built
        without them drops the schema the moment it lands. A live schema
        neither source can rebuild raises ``BackendDeploymentError``: the
        package would remove it and destroy its documents.
        """
        from cogniverse_core.registries.exceptions import BackendDeploymentError

        by_full_name: Dict[str, object] = {}
        for info in registry_schemas or []:
            by_full_name[info.full_schema_name] = info
        reserved: Dict[str, Dict[str, Any]] = {}
        if self._schema_registry is not None:
            reserved = self._schema_registry.reserved_schemas(set(deployed))

        candidates = [
            name
            for name in deployed
            if name not in known and name not in self._PROTECTED_SCHEMAS
        ]
        candidates.extend(
            sorted(
                name for name in reserved if name not in deployed and name not in known
            )
        )
        rebuilt: List[Any] = []
        unresolved: List[str] = []
        for full_name in candidates:
            info = by_full_name.get(full_name)
            if info is not None:
                definition = info.schema_definition
            elif full_name in reserved:
                definition = reserved[full_name]["schema_definition"]
            else:
                unresolved.append(full_name)
                continue
            try:
                rebuilt.append(self._parse_definition(definition))
            except Exception as exc:
                self._logger.error(
                    f"Schema {full_name} exists in Vespa but can't be "
                    f"reconstructed: {exc}"
                )
                unresolved.append(full_name)
        if unresolved:
            # A transient orphan clears on retry once its owner registers; a
            # persistent one is cleared by the reconciler, which drops every
            # orphan in one redeploy and so has a reconstructable survivor
            # set. A per-tenant delete cannot, because it leaves the other
            # orphans in that set and refuses here.
            raise BackendDeploymentError(
                f"Refusing to deploy: {len(unresolved)} schema(s) live in "
                f"Vespa have no registry entry and cannot be reconstructed "
                f"({sorted(unresolved)}); proceeding would remove them and "
                f"destroy their documents. Clear them with "
                f"POST /admin/reconcile-orphans?dry_run=false, which drops "
                f"every orphan together; deleting one tenant at a time is "
                f"refused here for as long as any orphan remains."
            )
        return rebuilt

    def upload_metadata_schemas(
        self, app_name: str = "cogniverse", allow_schema_removal: bool = False
    ) -> None:
        """
        Deploy organization and tenant metadata schemas for multi-tenant management.

        These schemas store org/tenant metadata and are used by the tenant management API.
        Schema definitions are imported from metadata_schemas.py (single source of truth).

        IMPORTANT: This method is schema-aware and preserves existing tenant schemas
        to avoid Vespa schema-removal errors. It queries SchemaRegistry for deployed
        schemas and includes them in the deployment package.

        Args:
            app_name: Name of the application (default: "cogniverse" to match standard app name)
            allow_schema_removal: Defaults to False — Vespa refuses (rather
                than executes) a deploy that would drop a live schema, so a
                merge that misses a peer tenant's not-yet-registered schema
                fails loudly instead of destroying its documents. Pass True
                only from a deliberate cleanup path that can prove the merged
                package is the authoritative full set (e.g. a test harness
                reclaiming a shared cluster).
        """
        from vespa.package import ApplicationPackage

        from cogniverse_vespa.metadata_schemas import (
            create_adapter_registry_schema,
            create_config_metadata_schema,
            create_organization_metadata_schema,
            create_tenant_metadata_schema,
        )

        def build_package():
            metadata_schemas = [
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
                create_config_metadata_schema(),
                create_adapter_registry_schema(),
            ]
            existing_schemas = self._get_existing_tenant_schemas()
            if self._schema_registry is not None:
                # The registry misses every schema whose activation another
                # process has not registered yet; the package must carry
                # those too, or activating it destroys their documents.
                deployed = self.list_deployed_document_types(raise_on_failure=True)
                existing_schemas.extend(
                    self.reconstruct_unknown_schemas(
                        deployed, known={schema.name for schema in existing_schemas}
                    )
                )
            self._logger.info(
                f"Deploying metadata schemas preserving "
                f"{len(existing_schemas)} tenant schemas"
            )
            return ApplicationPackage(
                name=app_name, schema=metadata_schemas + existing_schemas
            )

        try:
            # Deploy metadata + every schema live at build time. The build runs
            # inside the deployment lease and again on every conflict, so the
            # package never omits a peer that activated meanwhile.
            self._deploy_package(
                build_package, allow_schema_removal=allow_schema_removal
            )
            self._logger.info(
                "Successfully deployed metadata schemas: "
                "organization_metadata, tenant_metadata, config_metadata, adapter_registry"
            )

        except Exception as e:
            self._logger.error(f"Failed to deploy metadata schemas: {str(e)}")
            raise

    def get_tenant_schema_name(self, tenant_id: str, base_schema_name: str) -> str:
        """
        Generate tenant-specific schema name from base schema and tenant ID.

        ``tenant_id`` is canonicalized first (``acme`` → ``acme:acme``)
        so deploy and search paths converge on the same schema name
        regardless of which form the caller passed. Without this,
        depositories that wrote schemas with the bare form (e.g.
        admin tooling that hadn't applied ``require_tenant_id`` yet)
        would be unaddressable from request-handlers that canonicalize
        before calling here.

        Args:
            tenant_id: Tenant identifier (bare or canonical form)
            base_schema_name: Base schema name

        Returns:
            Tenant-specific schema name (e.g., "video_colpali_acme_acme")
        """
        if not tenant_id:
            return base_schema_name

        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        canonical = canonical_tenant_id(tenant_id)
        # Transform org:tenant to org_tenant for schema naming
        tenant_suffix = canonical.replace(":", "_")
        return f"{base_schema_name}_{tenant_suffix}"

    _PROTECTED_SCHEMAS = frozenset(
        {
            "adapter_registry",
            "config_metadata",
            "organization_metadata",
            "tenant_metadata",
        }
    )

    def delete_schema(self, tenant_id: str, base_schema_name: str) -> str:
        """Delete one tenant-namespaced schema from Vespa.

        Redeploys the application package without the target schema, using
        the contentTypeRemoval validation override, then tombstones the
        registry entry. If the registry write fails after Vespa removal, the
        failure is surfaced so the caller can retry the durable tombstone.

        Raises ValueError when the redeploy would also drop deployed
        schemas the registry does not know (the package is rebuilt from
        registry survivors, so those would silently vanish alongside the
        target).

        Returns the full tenant-namespaced schema name that was removed.
        """
        if not tenant_id:
            raise ValueError("tenant_id is required")
        if not base_schema_name:
            raise ValueError("base_schema_name is required")
        if not self._schema_registry:
            raise ValueError("schema_registry required for schema deletion")
        if base_schema_name in self._PROTECTED_SCHEMAS:
            raise ValueError(
                f"Refusing to delete system schema '{base_schema_name}'. "
                f"Protected schemas: {sorted(self._PROTECTED_SCHEMAS)}"
            )

        from cogniverse_core.common.tenant_utils import canonical_tenant_id

        target = self.get_tenant_schema_name(tenant_id, base_schema_name)
        # Check against the CANONICAL suffix that target was built from; the
        # raw tenant_id's suffix is only a substring of it (e.g. "_acme" vs
        # "_acme_acme") and would wrongly accept a cross-tenant target.
        tenant_suffix = "_" + canonical_tenant_id(tenant_id).replace(":", "_")
        if not target.endswith(tenant_suffix):
            raise ValueError(
                f"Computed target '{target}' does not carry the expected "
                f"tenant suffix '{tenant_suffix}'. Refusing to delete — this "
                f"is a defensive check against typo-driven cross-tenant deletes."
            )

        from vespa.package import ApplicationPackage

        from cogniverse_vespa.metadata_schemas import (
            create_adapter_registry_schema,
            create_config_metadata_schema,
            create_organization_metadata_schema,
            create_tenant_metadata_schema,
        )

        def build_package():
            survivors = [
                schema
                for schema in self._get_existing_tenant_schemas()
                if schema.name != target
            ]

            # The redeploy replaces the WHOLE application package with
            # metadata + survivors, so any deployed schema the registry does not
            # know would be silently dropped alongside the target — destroying
            # sibling data (e.g. an auto-deployed knowledge_graph schema).
            # Refuse instead; a failed enumeration propagates because guessing
            # the survivor set is how the data loss happens.
            try:
                deployed = self.list_deployed_document_types(raise_on_failure=True)
            except Exception as e:
                raise RuntimeError(
                    f"Cannot enumerate Vespa-deployed schemas before deleting "
                    f"'{target}': {e}"
                ) from e
            survivor_names = {schema.name for schema in survivors}
            # A peer's activation the registry has not seen yet survives too,
            # rebuilt from its deployment intent.
            for name, registration in self._schema_registry.reserved_schemas(
                set(deployed)
            ).items():
                if name == target or name in survivor_names:
                    continue
                survivors.append(
                    self._parse_definition(registration["schema_definition"])
                )
                survivor_names.add(name)
            would_drop = (
                set(deployed) - self._PROTECTED_SCHEMAS - survivor_names - {target}
            )
            if would_drop:
                raise ValueError(
                    f"Refusing to delete '{target}': redeploying without it would "
                    f"also drop {sorted(would_drop)} — deployed schemas the "
                    f"registry does not know and cannot reconstruct. Register "
                    f"them or remove them explicitly first (delete_tenant_schemas "
                    f"/ POST /admin/reconcile-orphans)."
                )

            metadata_schemas = [
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
                create_config_metadata_schema(),
                create_adapter_registry_schema(),
            ]
            self._logger.info(
                f"Deploying app package without '{target}' ({len(survivors)} survivors)"
            )
            return ApplicationPackage(
                name="cogniverse", schema=metadata_schemas + survivors
            )

        # The tombstone belongs inside the lease: between the redeploy and the
        # registry write the schema is gone from Vespa but still a survivor in
        # the registry, and a peer package built from that view would restore it.
        with self.deployment_lease() as lease:
            self._deploy_package(build_package, allow_schema_removal=True)

            # A holder stuck past its lease must not write the registry a
            # successor now owns.
            self._fence_tombstones(lease, [target])
            try:
                self._schema_registry.unregister_schema(tenant_id, base_schema_name)
            except Exception as e:
                self._logger.error(
                    f"Schema '{target}' removed from Vespa but registry tombstone "
                    f"write failed: {e}"
                )
                raise RuntimeError(
                    f"Schema '{target}' was removed from Vespa, but its registry "
                    f"tombstone failed: {e}"
                ) from e

        return target

    def _redeploy_dropping(
        self, deletion_targets: set, dropped_tenants: frozenset = frozenset()
    ) -> list:
        """Redeploy the application package without ``deletion_targets``.

        A pending activation of a schema of ``dropped_tenants`` (canonical
        ids of tenants being deleted) is not carried as a survivor: carrying
        it would activate a schema of a tenant whose delete is removing them.

        Enumerates every Vespa-deployed schema, excludes the deletion targets
        and metadata schemas, reconstructs each remaining survivor from the
        registry by full name or from its pending deployment intent, and
        raises ``BackendDeploymentError`` if any survivor is unreconstructable
        — a schema we cannot confirm is an orphan may be a peer tenant's live
        data, so we refuse rather than drop it. Returns the sorted list of
        names dropped from the running package.

        Used by both the single-tenant and bulk-tenant delete paths so the
        peer-orphan safeguard is shared.

        Runs under the cross-process deployment lease, which also covers the
        registry's deploy lock, and enumerates the deployed set INSIDE it —
        again for every conflict retry. Two redeploys that each snapshot
        before serializing both activate a package built from their own view,
        and the loser's package omits whatever the winner added, dropping a
        live schema together with its documents.
        """
        import json

        from vespa.package import ApplicationPackage

        from cogniverse_vespa.json_schema_parser import JsonSchemaParser
        from cogniverse_vespa.metadata_schemas import (
            create_adapter_registry_schema,
            create_config_metadata_schema,
            create_organization_metadata_schema,
            create_tenant_metadata_schema,
        )

        def enumerate_deployed():
            try:
                return self.list_deployed_document_types(raise_on_failure=True)
            except Exception as e:
                raise RuntimeError(
                    f"Cannot enumerate Vespa-deployed schemas before delete: {e}. "
                    f"Refusing to redeploy without an authoritative survivor "
                    f"list — a partial view risks dropping peer-tenant schemas."
                ) from e

        def build_package():
            deployed = enumerate_deployed()

            # A peer process's schema is live-but-unregistered for its whole
            # convergence wait (activation precedes registration), and its
            # activation may land between this enumeration and our redeploy. Its
            # pending deployment intent carries the exact definition; rebuild it
            # from there and ship it, so the package we activate never drops a
            # schema another process is in the middle of deploying.
            reserved = self._schema_registry.reserved_schemas(set(deployed))
            survivor_names = [
                name
                for name in deployed
                if name not in deletion_targets and name not in self._PROTECTED_SCHEMAS
            ]
            survivor_names.extend(
                sorted(
                    name
                    for name, registration in reserved.items()
                    if name not in deployed
                    and name not in deletion_targets
                    and registration["tenant_id"] not in dropped_tenants
                )
            )

            registry_by_full_name: Dict[str, object] = {}
            for info in self._schema_registry._get_all_schemas(strict=True) or []:
                registry_by_full_name[info.full_schema_name] = info

            parser = JsonSchemaParser()
            survivors = []
            unresolved: list[str] = []
            for full_name in survivor_names:
                info = registry_by_full_name.get(full_name)
                if info is not None:
                    schema_def = info.schema_definition
                elif full_name in reserved:
                    schema_def = reserved[full_name]["schema_definition"]
                else:
                    unresolved.append(full_name)
                    continue
                try:
                    if isinstance(schema_def, str):
                        schema_def = json.loads(schema_def)
                    survivors.append(parser.parse_schema(schema_def))
                except Exception as exc:
                    self._logger.error(
                        f"Cannot reconstruct survivor schema {full_name!r}: {exc}"
                    )
                    unresolved.append(full_name)

            if unresolved:
                # Refuse rather than drop a schema we cannot confirm is an orphan —
                # it may be a peer tenant's live data hidden by a transient registry
                # read failure.
                from cogniverse_core.registries.exceptions import (
                    BackendDeploymentError,
                )

                raise BackendDeploymentError(
                    f"refusing to redeploy: {len(unresolved)} deployed schema(s) "
                    f"have no registry record and cannot be confirmed as orphans "
                    f"(they may be a peer tenant's live data hidden by a registry "
                    f"read failure): {sorted(unresolved)}. Redeploying without "
                    f"them could drop live data. Resolve each — restore its "
                    f"registry record, add its base schema to the reconciler's "
                    f"KNOWN_BASES so it is attributed to a tenant, or remove it "
                    f"explicitly — then retry."
                )

            metadata_schemas = [
                create_organization_metadata_schema(),
                create_tenant_metadata_schema(),
                create_config_metadata_schema(),
                create_adapter_registry_schema(),
            ]
            self._logger.info(
                f"Redeploying to remove {len(deletion_targets)} schemas; "
                f"{len(survivors)} survivors"
            )
            return ApplicationPackage(
                name="cogniverse", schema=metadata_schemas + survivors
            )

        with self.deployment_lease():
            deleted_schemas = sorted(deletion_targets & set(enumerate_deployed()))
            if not deleted_schemas:
                return deleted_schemas

            self._deploy_package(build_package, allow_schema_removal=True)
            return deleted_schemas

    def delete_tenant_schemas(self, tenant_id: str) -> list:
        """Delete all schemas for one tenant.

        Unions registry-known names with Vespa-side orphans (filtered by
        tenant suffix), redeploys without them via ``_redeploy_dropping``,
        then tombstones the registry. The redeploy refuses if any
        unreconstructable peer-tenant orphan exists. Returns the list of
        full schema names dropped from Vespa.
        """
        with self.deployment_lease() as lease:
            if not self._schema_registry:
                raise ValueError(
                    "schema_registry required for tenant schema operations"
                )

            registry_full_names: list[str] = []
            registry_base_names: list[str] = []
            for info in self._schema_registry.get_tenant_schemas(
                tenant_id, strict=True
            ):
                registry_full_names.append(
                    self.get_tenant_schema_name(tenant_id, info.base_schema_name)
                )
                registry_base_names.append(info.base_schema_name)

            from cogniverse_core.common.tenant_utils import canonical_tenant_id

            tenant_suffix = "_" + canonical_tenant_id(tenant_id).replace(":", "_")
            try:
                deployed = self.list_deployed_document_types(raise_on_failure=True)
            except Exception as e:
                raise RuntimeError(
                    f"Cannot enumerate Vespa-deployed schemas before deleting "
                    f"tenant '{tenant_id}': {e}"
                ) from e
            registered_full_names = {
                info.full_schema_name
                for info in self._schema_registry._get_all_schemas(strict=True)
            }
            vespa_orphan_names = [
                name
                for name in deployed
                if name.endswith(tenant_suffix) and name not in registered_full_names
            ]
            deletion_targets = set(registry_full_names) | set(vespa_orphan_names)

            # Refuse (via _redeploy_dropping) rather than cascade into dropping a
            # peer-tenant orphan we cannot confirm is dead.
            deleted = self._redeploy_dropping(
                deletion_targets, frozenset({canonical_tenant_id(tenant_id)})
            )
            if deleted:
                self._logger.info(
                    f"Successfully removed tenant '{tenant_id}' schemas from Vespa"
                )

            tombstone_failures = []
            for index, base in enumerate(registry_base_names):
                self._fence_tombstones(
                    lease,
                    [
                        self.get_tenant_schema_name(tenant_id, pending)
                        for pending in registry_base_names[index:]
                    ],
                    [
                        (self.get_tenant_schema_name(tenant_id, failed), error)
                        for failed, error in tombstone_failures
                    ],
                )
                try:
                    self._schema_registry.unregister_schema(tenant_id, base)
                except Exception as e:
                    tombstone_failures.append((base, e))
                    self._logger.error(
                        f"Vespa removal succeeded but registry tombstone failed "
                        f"for {self.get_tenant_schema_name(tenant_id, base)!r}: {e}"
                    )
            if tombstone_failures:
                names = [
                    self.get_tenant_schema_name(tenant_id, base)
                    for base, _ in tombstone_failures
                ]
                raise RuntimeError(
                    f"Vespa removal completed, but registry tombstone failed for "
                    f"{names}: {tombstone_failures[0][1]}"
                ) from tombstone_failures[0][1]
            return deleted

    def delete_tenant_schemas_bulk(self, tenant_ids: list) -> list:
        """Atomically drop the schemas of multiple named tenants in one redeploy.

        For each input tenant, unions registry-known schemas with genuine
        Vespa-side orphans (suffix-matched, EXCLUDING any registered schema so a
        proper-suffix match cannot pull in a healthy peer), redeploys once, then
        tombstones the registry per tenant. Refuses (raises) when a survivor
        outside the named tenants cannot be reconstructed rather than absorbing
        it into the deletion — a schema that cannot be confirmed an orphan is
        never dropped. Returns the full list of schemas dropped.
        """
        with self.deployment_lease() as lease:
            if not self._schema_registry:
                raise ValueError(
                    "schema_registry required for tenant schema operations"
                )
            if not tenant_ids:
                return []

            try:
                deployed = self.list_deployed_document_types(raise_on_failure=True)
            except Exception as e:
                raise RuntimeError(
                    f"Cannot enumerate Vespa-deployed schemas before bulk delete: {e}"
                ) from e

            registered_full_names = {
                info.full_schema_name
                for info in (self._schema_registry._get_all_schemas(strict=True) or [])
            }

            deletion_targets: set = set()
            registry_bases_by_tenant: Dict[str, list] = {}
            from cogniverse_core.common.tenant_utils import canonical_tenant_id

            for tid in tenant_ids:
                bases: list = []
                for info in self._schema_registry.get_tenant_schemas(tid, strict=True):
                    bases.append(info.base_schema_name)
                    deletion_targets.add(
                        self.get_tenant_schema_name(tid, info.base_schema_name)
                    )
                registry_bases_by_tenant[tid] = bases
                suffix = "_" + canonical_tenant_id(tid).replace(":", "_")
                for name in deployed:
                    # Suffix-match genuine Vespa orphans only. A registered schema
                    # caught by a proper-suffix match — the healthy '..._acme_acme'
                    # matching the '_acme' of a legacy single-suffix orphan token —
                    # is live data for a DIFFERENT tenant and must never be swept in.
                    # The named tenant's own registered schemas are already added
                    # above via the registry loop.
                    if name.endswith(suffix) and name not in registered_full_names:
                        deletion_targets.add(name)

            # Refuse (via _redeploy_dropping) when a survivor outside the named
            # tenants cannot be reconstructed — dropping a schema we cannot confirm
            # is an orphan would wipe a healthy peer. Same contract as the
            # per-tenant path.
            deleted = self._redeploy_dropping(
                deletion_targets,
                frozenset(canonical_tenant_id(tid) for tid in tenant_ids),
            )
            if deleted:
                self._logger.info(
                    f"Successfully removed schemas for {len(tenant_ids)} tenants "
                    f"({len(deleted)} schemas dropped)"
                )

            tombstone_failures = []
            pending_tombstones = [
                self.get_tenant_schema_name(tid, base)
                for tid, bases in registry_bases_by_tenant.items()
                for base in bases
            ]
            for tid, bases in registry_bases_by_tenant.items():
                for base in bases:
                    self._fence_tombstones(
                        lease,
                        pending_tombstones,
                        [
                            (self.get_tenant_schema_name(failed_tid, failed), error)
                            for failed_tid, failed, error in tombstone_failures
                        ],
                    )
                    pending_tombstones.pop(0)
                    try:
                        self._schema_registry.unregister_schema(tid, base)
                    except Exception as e:
                        tombstone_failures.append((tid, base, e))
                        self._logger.error(
                            f"Vespa removal succeeded but registry tombstone "
                            f"failed for {self.get_tenant_schema_name(tid, base)!r}: {e}"
                        )
            if tombstone_failures:
                names = [
                    self.get_tenant_schema_name(tid, base)
                    for tid, base, _ in tombstone_failures
                ]
                raise RuntimeError(
                    f"Vespa removal completed, but registry tombstone failed for "
                    f"{names}: {tombstone_failures[0][2]}"
                ) from tombstone_failures[0][2]
            return deleted

    def delete_orphan_schemas(self, full_schema_names: list[str]) -> list[str]:
        """Delete exact deployed schemas that have no active registry record."""
        if not self._schema_registry:
            raise ValueError("schema_registry required for orphan schema operations")
        if not full_schema_names:
            return []

        targets = set(full_schema_names)
        protected = targets & self._PROTECTED_SCHEMAS
        if protected:
            raise ValueError(
                f"Refusing to delete protected schema(s): {sorted(protected)}"
            )

        # The guards below and the redeploy are one decision: without the lease
        # a peer could register or activate one of these names in between, and
        # the redeploy would drop a schema that is no longer an orphan.
        with self.deployment_lease():
            try:
                deployed = set(self.list_deployed_document_types(raise_on_failure=True))
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot enumerate Vespa-deployed schemas before orphan "
                    f"delete: {exc}"
                ) from exc

            missing = targets - deployed
            if missing:
                raise ValueError(
                    f"Refusing to delete schema(s) not deployed in Vespa: "
                    f"{sorted(missing)}"
                )

            registered = {
                info.full_schema_name
                for info in (self._schema_registry._get_all_schemas(strict=True) or [])
            }
            active = targets & registered
            if active:
                raise ValueError(
                    f"Refusing to delete registered schema(s): {sorted(active)}"
                )
            in_flight = targets & set(self._schema_registry.reserved_schemas(deployed))
            if in_flight:
                raise ValueError(
                    "Refusing to delete schema(s) whose activation is in flight in "
                    f"another process: {sorted(in_flight)}"
                )

            return self._redeploy_dropping(targets)

    def tenant_schema_exists(self, tenant_id: str, base_schema_name: str) -> bool:
        """
        Check if tenant schema exists in registry.

        Args:
            tenant_id: Tenant identifier
            base_schema_name: Base schema name

        Returns:
            True if schema exists, False otherwise

        Raises:
            ValueError: If schema_registry not configured
        """
        if not self._schema_registry:
            raise ValueError("schema_registry required for tenant schema operations")

        return self._schema_registry.schema_exists(tenant_id, base_schema_name)

    def list_deployed_document_types(self, raise_on_failure: bool = False) -> List[str]:
        """Return the document-type names currently deployed in Vespa.

        Reads the config server's application listing — read-after-write
        consistent with prepareandactivate.

        Args:
            raise_on_failure: When False (default), a config-server probe
                failure returns an empty list so callers can fall back to the
                registry. Delete/redeploy callers that build a survivor set MUST
                pass True: an empty list read as "no other schemas" lets the
                redeploy drop every peer-tenant schema and destroy its
                documents, so the enumeration failure must be fatal, not
                silently treated as an authoritative empty deployment.
        """
        import requests

        base_url = re.sub(r":\d+$", "", self.backend_endpoint)
        list_url = (
            f"{base_url}:{self.backend_port}"
            "/application/v2/tenant/default/application/default/"
            "environment/prod/region/default/instance/default/content/schemas/"
        )
        try:
            resp = requests.get(list_url, timeout=10)
            resp.raise_for_status()
        except requests.RequestException as exc:
            self._logger.warning(
                f"list_deployed_document_types: config-server probe failed: {exc}"
            )
            if raise_on_failure:
                raise
            return []

        try:
            entries = resp.json()
        except ValueError:
            if raise_on_failure:
                raise
            return []

        # Each entry is a URL ending in ``schemas/<name>.sd``.
        names = []
        for entry in entries:
            tail = entry.rsplit("/", 1)[-1]
            if tail.endswith(".sd"):
                names.append(tail[: -len(".sd")])
        return sorted(set(names))
