"""Unit tests for ModelLoader implementations in cogniverse_core."""

import builtins

import numpy as np
import pytest
import requests

from cogniverse_core.common.models import model_loaders
from cogniverse_core.common.models.model_loaders import (
    ColBERTModelLoader,
    ColPaliModelLoader,
    ColQwenModelLoader,
    ModelLoaderFactory,
)

_REMOTE_ONLY_SUBSTRINGS = (
    "ColQwen3/Tomoro models are remote-only",
    "inference_service_url",
    "They have no in-process loader.",
)

_MISSING_PYLATE_MESSAGE = (
    "Local ColBERT loading requires the optional 'pylate' "
    "dependency (install the project's [test] extra). For "
    "production, serve ColBERT via the PyLate service by setting "
    "inference_services.embedding on the profile (routes to "
    "RemoteColBERTLoader)."
)


@pytest.mark.unit
@pytest.mark.ci_fast
class TestColBERTModelLoaderMissingPylate:
    """Missing local PyLate directs callers to the served PyLate loader."""

    def test_loader_still_registered(self):
        # Never-delete rule: the loader stays in the factory registry.
        assert ModelLoaderFactory.LOADERS["colbert"] is ColBERTModelLoader

    def test_missing_pylate_raises_actionable_importerror(self, monkeypatch):
        # Make retries instant so the decorator's backoff doesn't slow the test.
        monkeypatch.setattr(
            "cogniverse_core.common.utils.retry.time.sleep", lambda *a, **k: None
        )

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "pylate" or name.startswith("pylate."):
                raise ImportError("No module named 'pylate'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        loader = ColBERTModelLoader(
            model_name="lightonai/GTE-ModernColBERT-v1",
            config={"device": "cpu"},
        )

        with pytest.raises(ImportError) as excinfo:
            loader.load_model()

        msg = str(excinfo.value)
        assert "Local ColBERT loading requires the optional 'pylate'" in msg
        assert "inference_services.embedding" in msg
        assert "RemoteColBERTLoader" in msg
        assert msg == _MISSING_PYLATE_MESSAGE
        assert type(excinfo.value.__cause__) is ImportError
        assert str(excinfo.value.__cause__) == "No module named 'pylate'"

    def test_concurrent_missing_pylate_preserves_errors(self, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier, Lock, local

        monkeypatch.setattr(
            "cogniverse_core.common.utils.retry.time.sleep", lambda *a, **k: None
        )
        barrier = Barrier(2)
        lock = Lock()
        caller = local()
        attempts = {}
        real_import = builtins.__import__

        def missing_import(name, *args, **kwargs):
            if name == "pylate" or name.startswith("pylate."):
                with lock:
                    attempts[caller.model_name] = attempts.get(caller.model_name, 0) + 1
                barrier.wait(timeout=5)
                raise ImportError(f"No module named 'pylate' for {caller.model_name}")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", missing_import)

        def load_missing(model_name):
            caller.model_name = model_name
            loader = ColBERTModelLoader(model_name, config={"device": "cpu"})
            with pytest.raises(ImportError) as excinfo:
                loader.load_model()
            return excinfo.value

        model_names = ("lightonai/GTE-ModernColBERT-v1", "lightonai/LateOn")
        with ThreadPoolExecutor(max_workers=2) as pool:
            errors = list(pool.map(load_missing, model_names))

        assert attempts == {
            "lightonai/GTE-ModernColBERT-v1": 3,
            "lightonai/LateOn": 3,
        }
        assert [str(error) for error in errors] == [_MISSING_PYLATE_MESSAGE] * 2
        assert [type(error.__cause__) for error in errors] == [ImportError] * 2
        assert [str(error.__cause__) for error in errors] == [
            "No module named 'pylate' for lightonai/GTE-ModernColBERT-v1",
            "No module named 'pylate' for lightonai/LateOn",
        ]


@pytest.mark.unit
class TestColQwen3RemoteOnlyGuard:
    """ColQwen3/Tomoro (model_type ``qwen3_vl``) is served by vLLM only and
    has no in-process loader. The loaders raise a clear remote-only
    RuntimeError that tells the operator to serve via vLLM and set
    ``inference_service_url``, including when a local load fails with the
    ``qwen3_vl`` architecture signature.
    """

    @pytest.fixture(autouse=True)
    def _instant_retries(self, monkeypatch):
        monkeypatch.setattr(
            "cogniverse_core.common.utils.retry.time.sleep", lambda *a, **k: None
        )

    @pytest.mark.parametrize(
        "loader_cls,model_loader",
        [(ColPaliModelLoader, "colpali"), (ColQwenModelLoader, "colqwen")],
    )
    def test_proactive_name_match_raises_remote_only(self, loader_cls, model_loader):
        loader = loader_cls(
            model_name="TomoroAI/tomoro-colqwen3-embed-4b",
            config={"device": "cpu", "model_loader": model_loader},
        )
        with pytest.raises(RuntimeError) as excinfo:
            loader.load_model()

        msg = str(excinfo.value)
        for substr in _REMOTE_ONLY_SUBSTRINGS:
            assert substr in msg
        # The proactive guard must NOT surface the bare arch KeyError.
        assert "KeyError" not in msg

    def test_qwen3_vl_keyerror_is_wrapped(self, monkeypatch):
        """A non-name-detectable load that still fails with the qwen3_vl
        arch signature is re-raised as the clear remote-only error rather
        than the bare ``KeyError: 'qwen3_vl_text'``."""
        import colpali_engine.models as cem

        class _Boom:
            @staticmethod
            def from_pretrained(*a, **k):
                raise KeyError("qwen3_vl_text")

        monkeypatch.setattr(cem, "ColIdefics3", _Boom, raising=False)

        # A name colpali_engine accepts as ColPali but whose weights are
        # actually qwen3_vl — bypasses the proactive name guard, hits the load.
        loader = ColPaliModelLoader(
            model_name="vidore/colpali-v1.3",
            config={"device": "cpu", "model_loader": "colpali"},
        )
        with pytest.raises(RuntimeError) as excinfo:
            loader.load_model()

        msg = str(excinfo.value)
        assert "remote-only" in msg
        assert "qwen3_vl_text" not in msg

    def test_supported_colpali_load_failure_not_masked(self, monkeypatch):
        """A genuine (non-qwen3_vl) load failure for a supported model must
        propagate as-is, not be swallowed into the remote-only message."""
        import colpali_engine.models as cem

        class _Boom:
            @staticmethod
            def from_pretrained(*a, **k):
                raise OSError("connection reset while downloading weights")

        monkeypatch.setattr(cem, "ColIdefics3", _Boom, raising=False)

        loader = ColPaliModelLoader(
            model_name="vidore/colpali-v1.3",
            config={"device": "cpu", "model_loader": "colpali"},
        )
        with pytest.raises(OSError) as excinfo:
            loader.load_model()
        assert "connection reset" in str(excinfo.value)

    @pytest.mark.parametrize(
        "encoder_factory",
        ["ColPaliQueryEncoder", "ColQwenQueryEncoder"],
    )
    def test_local_query_encoder_for_tomoro_raises_remote_only(self, encoder_factory):
        """Constructing the local query encoder (no inference_service_url)
        for a Tomoro model surfaces the remote-only RuntimeError."""
        from cogniverse_core.query import encoders

        factory = getattr(encoders, encoder_factory)
        with pytest.raises(RuntimeError) as excinfo:
            factory("TomoroAI/tomoro-colqwen3-embed-4b")

        msg = str(excinfo.value)
        for substr in _REMOTE_ONLY_SUBSTRINGS:
            assert substr in msg


@pytest.mark.unit
@pytest.mark.ci_fast
class TestProcessImagesVllmConcurrent:
    """The vLLM pooling client posts one request per image concurrently; the
    returned embeddings must line up with the input image order regardless of
    completion order."""

    def _client_with_recorded_posts(self, images, tokens=lambda index: 1):
        import base64
        import io
        import threading
        from unittest.mock import MagicMock

        from cogniverse_core.common.models.model_loaders import (
            RemoteInferenceClient,
        )

        client = RemoteInferenceClient(endpoint_url="http://unused:1")

        # Map each image's PNG b64 (exactly as the client encodes it) to its
        # input position so the fake response is request-derived — immune to
        # thread completion order.
        b64_to_index = {}
        for i, img in enumerate(images):
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64_to_index[base64.b64encode(buf.getvalue()).decode("utf-8")] = i

        threads = set()
        # Block every request until all are in flight so the pool must use one
        # worker per image; without this a fast fake lets one thread serve the
        # whole batch and the fan-out count becomes racy.
        barrier = threading.Barrier(len(images))

        def fake_post(url, json=None, timeout=None):
            threads.add(threading.current_thread().name)
            barrier.wait(timeout=5)
            assert json["encoding_format"] == "base64"
            b64 = json["messages"][0]["content"][0]["image_url"]["url"].split(
                "base64,", 1
            )[1]
            idx = b64_to_index[b64]
            vectors = np.full((tokens(idx), 320), float(idx), dtype=np.float32)
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "data": [{"data": base64.b64encode(vectors.tobytes()).decode()}],
                "model": "m",
                "usage": {},
            }
            return resp

        client.session = MagicMock()
        client.session.post.side_effect = fake_post
        return client, threads

    def test_batch_results_preserve_input_order(self):
        from PIL import Image as PILImage

        images = [PILImage.new("RGB", (2, 2), color=(i, 0, 0)) for i in range(6)]
        client, threads = self._client_with_recorded_posts(images)

        result = client.process_images_vllm(images, model_name="m")

        assert client.session.post.call_count == 6
        embeddings = result["embeddings"]
        assert len(embeddings) == 6
        for i in range(6):
            assert float(np.asarray(embeddings[i])[0][0]) == float(i)
        # Multi-image batches must fan out over worker threads.
        assert len(threads) > 1

    def test_equal_token_counts_stack_into_one_float32_array(self):
        from PIL import Image as PILImage

        images = [PILImage.new("RGB", (2, 2), color=(i, 0, 0)) for i in range(3)]
        client, _ = self._client_with_recorded_posts(images, tokens=lambda i: 2)

        embeddings = client.process_images_vllm(images, model_name="m")["embeddings"]

        assert embeddings.dtype == np.float32
        assert embeddings.tolist() == [
            [[0.0] * 320, [0.0] * 320],
            [[1.0] * 320, [1.0] * 320],
            [[2.0] * 320, [2.0] * 320],
        ]

    def test_ragged_token_counts_keep_one_float32_array_per_image(self):
        from PIL import Image as PILImage

        images = [PILImage.new("RGB", (2, 2), color=(i, 0, 0)) for i in range(3)]
        client, _ = self._client_with_recorded_posts(images, tokens=lambda i: i + 1)

        embeddings = client.process_images_vllm(images, model_name="m")["embeddings"]

        assert (embeddings.dtype, embeddings.shape) == (np.dtype(object), (3,))
        assert [row.dtype for row in embeddings] == [np.float32] * 3
        assert [row.tolist() for row in embeddings] == [
            [[0.0] * 320],
            [[1.0] * 320, [1.0] * 320],
            [[2.0] * 320, [2.0] * 320, [2.0] * 320],
        ]

    def test_a_payload_that_is_not_whole_vectors_is_refused(self):
        import base64
        from unittest.mock import MagicMock

        from PIL import Image as PILImage

        from cogniverse_core.common.models.model_loaders import (
            RemoteInferenceClient,
        )

        client = RemoteInferenceClient(endpoint_url="http://unused:1")
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "data": [
                {"data": base64.b64encode(np.zeros(321, np.float32).tobytes()).decode()}
            ]
        }
        client.session = MagicMock()
        client.session.post.return_value = resp

        with pytest.raises(ValueError) as caught:
            client.process_images_vllm([PILImage.new("RGB", (2, 2))], model_name="m")

        assert str(caught.value) == (
            "vllm_colpali at http://unused:1 returned 321 values, not a whole "
            "number of 320-dim token vectors"
        )

    def test_single_image_returns_bare_array(self):
        from PIL import Image as PILImage

        images = [PILImage.new("RGB", (2, 2), color=(0, 0, 0))]
        client, _ = self._client_with_recorded_posts(images)

        result = client.process_images_vllm(images, model_name="m")

        assert client.session.post.call_count == 1
        arr = np.asarray(result["embeddings"])
        assert arr.shape == (1, 320)


class TestPerKeyModelLoadLocks:
    """A cold load of one model must not block cache hits for another —
    the single global lock previously serialized every lookup behind any
    in-flight (minutes-long) load."""

    def test_cache_hit_returns_while_other_model_loads(self, monkeypatch):
        import threading
        import time

        from cogniverse_core.common.models import model_loaders as ml

        monkeypatch.setattr(ml, "_model_cache", ml.OrderedDict(), raising=True)

        # Pre-warm model A in the cache (no parameters attr → fast path).
        ml._model_cache["model-a"] = ("model_a", "proc_a")

        slow_load_started = threading.Event()
        release_slow_load = threading.Event()

        class _SlowLoader:
            def load_model(self):
                slow_load_started.set()
                assert release_slow_load.wait(timeout=5), "test deadlock"
                return "model_b", "proc_b"

        monkeypatch.setattr(
            ml.ModelLoaderFactory,
            "create_loader",
            staticmethod(
                lambda name, config, logger=None, *, _resolved_headers=None: (
                    _SlowLoader()
                )
            ),
        )

        results = {}

        def load_b():
            results["b"] = ml.get_or_load_model("model-b", {}, None)

        loader_thread = threading.Thread(target=load_b)
        loader_thread.start()
        assert slow_load_started.wait(timeout=5)

        # While B is mid-load, a cache hit for A must return immediately.
        t0 = time.perf_counter()
        hit = ml.get_or_load_model("model-a", {}, None)
        elapsed = time.perf_counter() - t0
        assert hit == ("model_a", "proc_a")
        assert elapsed < 1.0, (
            f"cache hit blocked {elapsed:.2f}s behind an unrelated cold load"
        )

        release_slow_load.set()
        loader_thread.join(timeout=5)
        assert results["b"] == ("model_b", "proc_b")
        assert ml._model_cache["model-b"] == ("model_b", "proc_b")


@pytest.mark.unit
@pytest.mark.ci_fast
class TestQueryEncodeTimeout:
    """The per-query text-encode POST must fail fast on a dead endpoint —
    a 1800s timeout on the search hot path hangs every query for 30 min."""

    def test_query_encode_uses_bounded_timeout(self):
        import socket
        import threading
        import time

        import requests

        from cogniverse_core.common.models.model_loaders import RemoteInferenceClient
        from cogniverse_core.common.utils.circuit_breaker import CircuitBreaker

        # A real TCP endpoint that accepts the connection but never replies.
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        held = []

        def accept_and_hang():
            try:
                conn, _ = server.accept()
                held.append(conn)  # hold the connection open, send nothing
            except OSError:
                pass

        threading.Thread(target=accept_and_hang, daemon=True).start()

        CircuitBreaker.reset_registry()
        client = RemoteInferenceClient(endpoint_url=f"http://127.0.0.1:{port}")
        client.query_encode_timeout_s = 1.0  # inject a tiny budget

        captured = {}

        def worker():
            start = time.monotonic()
            try:
                client.process_queries_vllm(["cats"], model_name="m")
            except BaseException as exc:  # noqa: BLE001
                captured["exc"] = exc
            finally:
                captured["elapsed"] = time.monotonic() - start

        w = threading.Thread(target=worker, daemon=True)
        w.start()
        w.join(timeout=5.0)

        try:
            assert not w.is_alive(), (
                "query encode did not return within 5s — the timeout is not "
                "bounded (still the 1800s literal)"
            )
            assert isinstance(captured.get("exc"), requests.exceptions.Timeout)
            assert captured["elapsed"] < 3.0
        finally:
            server.close()
            for c in held:
                try:
                    c.close()
                except OSError:
                    pass


class TestGlinerDevice:
    """get_or_load_gliner honors the requested torch device for local models."""

    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        from cogniverse_core.common.models import model_loaders

        model_loaders._gliner_cache.clear()
        yield
        model_loaders._gliner_cache.clear()

    def test_non_cpu_device_moves_local_model_and_keys_cache(self, monkeypatch):
        import gliner

        from cogniverse_core.common.models.model_loaders import get_or_load_gliner

        moved = {"to": None}

        class _FakeModel:
            def to(self, device):
                moved["to"] = device
                return self

        monkeypatch.setattr(
            gliner.GLiNER, "from_pretrained", lambda *a, **k: _FakeModel()
        )

        m_cuda = get_or_load_gliner("fake/gliner", device="cuda")
        assert isinstance(m_cuda, _FakeModel)
        assert moved["to"] == "cuda"

        # cpu leaves from_pretrained's placement untouched, and device is part
        # of the cache key so it is a distinct instance from the cuda one.
        moved["to"] = None
        m_cpu = get_or_load_gliner("fake/gliner", device="cpu")
        assert moved["to"] is None
        assert m_cpu is not m_cuda

    def test_local_load_failure_raises_with_model_context(self, monkeypatch):
        import gliner

        from cogniverse_core.common.models import model_loaders

        failure = OSError("controlled weight read failure")

        def fail_load(*args, **kwargs):
            raise failure

        monkeypatch.setattr(gliner.GLiNER, "from_pretrained", fail_load)

        with pytest.raises(
            RuntimeError,
            match=(
                "Failed to load local GLiNER model 'fake/broken-gliner': "
                "controlled weight read failure"
            ),
        ) as excinfo:
            model_loaders.get_or_load_gliner("fake/broken-gliner")

        assert excinfo.value.__cause__ is failure
        assert model_loaders._gliner_cache == model_loaders.OrderedDict()

    def test_local_loader_rejects_missing_model_instance(self, monkeypatch):
        import gliner

        from cogniverse_core.common.models import model_loaders

        monkeypatch.setattr(
            gliner.GLiNER,
            "from_pretrained",
            lambda *args, **kwargs: None,
        )

        with pytest.raises(
            RuntimeError,
            match=(
                "Failed to load local GLiNER model 'fake/empty-gliner': "
                "GLiNER.from_pretrained returned no model"
            ),
        ):
            model_loaders.get_or_load_gliner("fake/empty-gliner")

        assert model_loaders._gliner_cache == model_loaders.OrderedDict()

    def test_device_move_failure_raises_without_caching_wrong_device(self, monkeypatch):
        import gliner

        from cogniverse_core.common.models import model_loaders

        failure = RuntimeError("CUDA driver unavailable")

        class _WrongDeviceModel:
            def to(self, device):
                raise failure

        monkeypatch.setattr(
            gliner.GLiNER,
            "from_pretrained",
            lambda *args, **kwargs: _WrongDeviceModel(),
        )

        with pytest.raises(
            RuntimeError,
            match=(
                "Failed to move local GLiNER model 'fake/gliner' to device "
                "'cuda': CUDA driver unavailable"
            ),
        ) as excinfo:
            model_loaders.get_or_load_gliner("fake/gliner", device="cuda")

        assert excinfo.value.__cause__ is failure
        assert model_loaders._gliner_cache == model_loaders.OrderedDict()

    def test_device_move_rejects_missing_model_instance(self, monkeypatch):
        import gliner

        from cogniverse_core.common.models import model_loaders

        class _MissingMovedModel:
            def to(self, device):
                return None

        monkeypatch.setattr(
            gliner.GLiNER,
            "from_pretrained",
            lambda *args, **kwargs: _MissingMovedModel(),
        )

        with pytest.raises(
            RuntimeError,
            match=(
                "Failed to move local GLiNER model 'fake/gliner' to device "
                "'cuda': model.to returned no model"
            ),
        ):
            model_loaders.get_or_load_gliner("fake/gliner", device="cuda")

        assert model_loaders._gliner_cache == model_loaders.OrderedDict()


@pytest.mark.unit
def _serve_sidecar(handler_fn):
    """A real HTTP server answering every POST with ``handler_fn(path, body,
    authorization) -> (status, payload_bytes)``."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            status, payload = handler_fn(
                self.path,
                body,
                self.headers.get("Authorization"),
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class TestRemoteGlinerClientHTTPContract:
    """Exercise RemoteGlinerClient against a real sidecar-shaped HTTP server."""

    def _serve(self, handler_fn):
        return _serve_sidecar(handler_fn)

    def test_entities_round_trip_with_exact_request_payload(self):
        import json

        from cogniverse_core.common.models.model_loaders import RemoteGlinerClient

        seen = {}

        def handler(path, body, authorization):
            seen["path"] = path
            seen["payload"] = json.loads(body)
            seen["authorization"] = authorization
            return 200, json.dumps(
                {
                    "entities": [
                        {
                            "text": "Marie Curie",
                            "label": "person",
                            "score": 0.93,
                            "start": 0,
                            "end": 11,
                        },
                        {
                            "text": "radium",
                            "label": "chemical",
                            "score": 0.88,
                            "start": 24,
                            "end": 30,
                        },
                    ],
                    "model": "gliner_large-v2.1",
                }
            ).encode()

        server, url = self._serve(handler)
        try:
            client = RemoteGlinerClient(
                url,
                "gliner_large-v2.1",
                api_key="gliner-modal-secret",
            )
            entities = client.predict_entities(
                "Marie Curie discovered radium",
                ["person", "chemical"],
                threshold=0.5,
            )
        finally:
            server.shutdown()

        assert seen["path"] == "/predict_entities"
        assert seen["authorization"] == "Bearer gliner-modal-secret"
        assert seen["payload"] == {
            "text": "Marie Curie discovered radium",
            "labels": ["person", "chemical"],
            "threshold": 0.5,
            "model": "gliner_large-v2.1",
        }
        assert entities == [
            {
                "text": "Marie Curie",
                "label": "person",
                "score": 0.93,
                "start": 0,
                "end": 11,
            },
            {
                "text": "radium",
                "label": "chemical",
                "score": 0.88,
                "start": 24,
                "end": 30,
            },
        ]

    def test_concurrent_requests_preserve_each_response(self):
        import json
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from cogniverse_core.common.models.model_loaders import RemoteGlinerClient

        scores = (0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97)

        def handler(path, body, authorization):
            request = json.loads(body)
            index = int(request["text"].removeprefix("entity-"))
            return 200, json.dumps(
                {
                    "entities": [
                        {
                            "text": request["text"],
                            "label": "concept",
                            "score": scores[index],
                            "start": index,
                            "end": index + 8,
                        }
                    ],
                    "model": "gliner_large-v2.1",
                }
            ).encode()

        server, url = self._serve(handler)
        client = RemoteGlinerClient(url, "gliner_large-v2.1")
        barrier = threading.Barrier(8)

        def predict(index):
            barrier.wait(timeout=5)
            return client.predict_entities(f"entity-{index}", ["concept"])

        try:
            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(predict, range(8)))
        finally:
            server.shutdown()

        assert results == [
            [
                {
                    "text": "entity-0",
                    "label": "concept",
                    "score": 0.9,
                    "start": 0,
                    "end": 8,
                }
            ],
            [
                {
                    "text": "entity-1",
                    "label": "concept",
                    "score": 0.91,
                    "start": 1,
                    "end": 9,
                }
            ],
            [
                {
                    "text": "entity-2",
                    "label": "concept",
                    "score": 0.92,
                    "start": 2,
                    "end": 10,
                }
            ],
            [
                {
                    "text": "entity-3",
                    "label": "concept",
                    "score": 0.93,
                    "start": 3,
                    "end": 11,
                }
            ],
            [
                {
                    "text": "entity-4",
                    "label": "concept",
                    "score": 0.94,
                    "start": 4,
                    "end": 12,
                }
            ],
            [
                {
                    "text": "entity-5",
                    "label": "concept",
                    "score": 0.95,
                    "start": 5,
                    "end": 13,
                }
            ],
            [
                {
                    "text": "entity-6",
                    "label": "concept",
                    "score": 0.96,
                    "start": 6,
                    "end": 14,
                }
            ],
            [
                {
                    "text": "entity-7",
                    "label": "concept",
                    "score": 0.97,
                    "start": 7,
                    "end": 15,
                }
            ],
        ]

    def test_explicit_empty_entities_list_is_valid(self):
        import json

        from cogniverse_core.common.models.model_loaders import RemoteGlinerClient

        server, url = self._serve(
            lambda p, b, auth: (
                200,
                json.dumps({"entities": [], "model": "gliner_large-v2.1"}).encode(),
            )
        )
        try:
            client = RemoteGlinerClient(url, "gliner_large-v2.1")
            assert client.predict_entities("text", ["person"]) == []
        finally:
            server.shutdown()

    @pytest.mark.parametrize(
        "payload,reason",
        [
            ([], "must be a JSON object"),
            ({"model": "gliner_large-v2.1"}, "must contain 'entities'"),
            (
                {"entities": None, "model": "gliner_large-v2.1"},
                "'entities' must be a list",
            ),
            (
                {"entities": {}, "model": "gliner_large-v2.1"},
                "'entities' must be a list",
            ),
            (
                {"entities": ["Marie Curie"], "model": "gliner_large-v2.1"},
                "entity at index 0 must be an object",
            ),
            (
                {
                    "entities": [
                        {
                            "text": "Marie Curie",
                            "label": "person",
                            "score": 0.93,
                        }
                    ],
                    "model": "gliner_large-v2.1",
                },
                (
                    "entity at index 0 must have exactly fields "
                    "['text', 'label', 'score', 'start', 'end']"
                ),
            ),
            (
                {
                    "entities": [
                        {
                            "text": "Marie Curie",
                            "label": "person",
                            "score": 0.93,
                            "start": 0,
                            "end": 11,
                            "confidence": 0.93,
                        }
                    ],
                    "model": "gliner_large-v2.1",
                },
                (
                    "entity at index 0 must have exactly fields "
                    "['text', 'label', 'score', 'start', 'end']"
                ),
            ),
            (
                {
                    "entities": [
                        {
                            "text": None,
                            "label": "person",
                            "score": 0.93,
                            "start": 0,
                            "end": 11,
                        }
                    ],
                    "model": "gliner_large-v2.1",
                },
                "entity at index 0 field 'text' must be a string",
            ),
            (
                {
                    "entities": [
                        {
                            "text": "Marie Curie",
                            "label": 17,
                            "score": 0.93,
                            "start": 0,
                            "end": 11,
                        }
                    ],
                    "model": "gliner_large-v2.1",
                },
                "entity at index 0 field 'label' must be a string",
            ),
            (
                {
                    "entities": [
                        {
                            "text": "Marie Curie",
                            "label": "person",
                            "score": "0.93",
                            "start": 0,
                            "end": 11,
                        }
                    ],
                    "model": "gliner_large-v2.1",
                },
                "entity at index 0 field 'score' must be a number",
            ),
            (
                {
                    "entities": [
                        {
                            "text": "Marie Curie",
                            "label": "person",
                            "score": 0.93,
                            "start": False,
                            "end": 11,
                        }
                    ],
                    "model": "gliner_large-v2.1",
                },
                "entity at index 0 field 'start' must be an integer or null",
            ),
            (
                {
                    "entities": [
                        {
                            "text": "Marie Curie",
                            "label": "person",
                            "score": 0.93,
                            "start": 0,
                            "end": 11.5,
                        }
                    ],
                    "model": "gliner_large-v2.1",
                },
                "entity at index 0 field 'end' must be an integer or null",
            ),
        ],
    )
    def test_malformed_success_response_raises(self, payload, reason):
        import json

        from cogniverse_core.common.models.model_loaders import RemoteGlinerClient

        server, url = self._serve(
            lambda p, b, auth: (200, json.dumps(payload).encode())
        )
        endpoint = f"{url}/predict_entities"
        try:
            client = RemoteGlinerClient(url, "gliner_large-v2.1")
            with pytest.raises(ValueError) as excinfo:
                client.predict_entities("Marie Curie", ["person"])
        finally:
            server.shutdown()

        assert str(excinfo.value) == f"Remote GLiNER response from {endpoint} {reason}"

    def test_server_error_raises_not_empty_list(self):
        """A 5xx (sidecar outage) must RAISE — swallowing it to [] made the
        gateway's entity_extraction_failed degrade branch unreachable on the
        remote path, so an outage read as a genuine no-entities routing signal.
        Only an explicit empty entities list is a valid [] response."""
        import requests

        from cogniverse_core.common.models.model_loaders import RemoteGlinerClient

        server, url = self._serve(lambda p, b, auth: (500, b"{}"))
        try:
            client = RemoteGlinerClient(url, "gliner_large-v2.1")
            with pytest.raises(requests.exceptions.HTTPError):
                client.predict_entities("text", ["person"])
        finally:
            server.shutdown()

    def test_connection_refused_raises(self):
        """A dead sidecar (connection refused) is an outage, not empty."""
        import requests

        from cogniverse_core.common.models.model_loaders import RemoteGlinerClient

        # Nothing listening on this port.
        client = RemoteGlinerClient("http://127.0.0.1:1", "gliner_large-v2.1")
        with pytest.raises(requests.exceptions.RequestException):
            client.predict_entities("text", ["person"])

    def test_get_or_load_gliner_returns_remote_client_for_url(self):
        from cogniverse_core.common.models.model_loaders import (
            RemoteGlinerClient,
            get_or_load_gliner,
        )

        loaded = get_or_load_gliner(
            "gliner_large-v2.1", inference_url="http://gliner:8080"
        )
        assert isinstance(loaded, RemoteGlinerClient)
        assert loaded._url == "http://gliner:8080"

    def test_modal_remote_cache_uses_environment_credential_concurrently(
        self, monkeypatch
    ):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from cogniverse_core.common.models import model_loaders

        token = "shared-production-key"
        monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", token)
        model_loaders._gliner_cache.clear()
        barrier = threading.Barrier(8)

        def resolve(_: int):
            barrier.wait(timeout=5)
            return model_loaders.get_or_load_gliner(
                "urchade/gliner_medium-v2.1",
                inference_url="https://gliner.modal.run",
            )

        with ThreadPoolExecutor(max_workers=8) as executor:
            clients = list(executor.map(resolve, range(8)))

        assert len({id(client) for client in clients}) == 1
        assert clients[0]._session.headers["Authorization"] == f"Bearer {token}"
        cache_keys = repr(tuple(model_loaders._gliner_cache))
        assert token not in cache_keys

    def test_modal_remote_requires_environment_credential(self, monkeypatch):
        from cogniverse_core.common.models.model_loaders import RemoteGlinerClient

        monkeypatch.delenv("COGNIVERSE_INFERENCE_API_KEY", raising=False)
        with pytest.raises(
            RuntimeError,
            match="Modal inference endpoint requires COGNIVERSE_INFERENCE_API_KEY",
        ):
            RemoteGlinerClient(
                "https://gliner.modal.run",
                "urchade/gliner_large-v2.1",
            )


@pytest.mark.unit
class TestRemoteClapClientHTTPContract:
    """Exercise RemoteClapClient against a real sidecar-shaped HTTP server."""

    def _serve(self, handler_fn):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                status, payload = handler_fn(
                    self.path,
                    body,
                    self.headers.get("Authorization"),
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, f"http://127.0.0.1:{server.server_address[1]}"

    def test_text_embedding_round_trip_with_exact_request_payload(self):
        import json

        from cogniverse_core.common.models.model_loaders import RemoteClapClient

        seen = {}

        def handler(path, body, authorization):
            seen["path"] = path
            seen["payload"] = json.loads(body)
            seen["authorization"] = authorization
            return 200, json.dumps({"vec": [0.25] * 512}).encode()

        server, url = self._serve(handler)
        try:
            client = RemoteClapClient(url, api_key="clap-modal-secret")
            vector = client.generate_acoustic_text_embedding("rain on a tin roof")
        finally:
            server.shutdown()

        assert seen["path"] == "/embed/text"
        assert seen["authorization"] == "Bearer clap-modal-secret"
        assert seen["payload"] == {"text": "rain on a tin roof"}
        assert vector.dtype == np.float32
        assert vector.tolist() == [0.25] * 512

    def test_non_200_raises_with_url_and_cause(self):
        import requests

        from cogniverse_core.common.models.model_loaders import RemoteClapClient

        server, url = self._serve(lambda p, b, auth: (503, b"{}"))
        endpoint = f"{url}/embed/text"
        try:
            client = RemoteClapClient(url)
            with pytest.raises(RuntimeError) as excinfo:
                client.generate_acoustic_text_embedding("rain")
        finally:
            server.shutdown()

        assert str(excinfo.value) == (
            f"CLAP request to {endpoint} failed: HTTPError: 503 Server Error: "
            f"Service Unavailable for url: {endpoint}"
        )
        assert isinstance(excinfo.value.__cause__, requests.HTTPError)

    def test_short_vector_response_raises_exact_error(self):
        import json

        from cogniverse_core.common.models.model_loaders import RemoteClapClient

        server, url = self._serve(
            lambda p, b, auth: (
                200,
                json.dumps({"vec": [0.25] * 511}).encode(),
            )
        )
        endpoint = f"{url}/embed/text"
        try:
            client = RemoteClapClient(url)
            with pytest.raises(ValueError) as excinfo:
                client.generate_acoustic_text_embedding("rain")
        finally:
            server.shutdown()

        assert (
            str(excinfo.value)
            == f"Remote CLAP response from {endpoint} 'vec' must contain exactly "
            "512 floats, got 511"
        )


def test_remote_inference_client_uses_modal_environment_credential(monkeypatch):
    from cogniverse_core.common.models.model_loaders import RemoteInferenceClient

    token = "shared-production-key"
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", token)

    client = RemoteInferenceClient("https://colpali.modal.run")

    assert client.session.headers["Authorization"] == f"Bearer {token}"


def test_remote_inference_client_rejects_modal_caller_key(monkeypatch):
    from cogniverse_core.common.models.model_loaders import RemoteInferenceClient

    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", "shared-production-key")
    with pytest.raises(ValueError, match="api_key.*Modal"):
        RemoteInferenceClient(
            "https://colpali.modal.run",
            api_key="caller-specific-key",
        )


@pytest.mark.parametrize(
    "loader_name,model_name",
    [
        ("colbert", "lightonai/LateOn"),
        ("whisper", "openai/whisper-large-v3-turbo"),
    ],
)
def test_specialized_modal_loaders_use_environment_credential(
    monkeypatch, loader_name, model_name
):
    from cogniverse_core.common.models.model_loaders import ModelLoaderFactory

    token = "shared-production-key"
    monkeypatch.setenv("COGNIVERSE_INFERENCE_API_KEY", token)
    loader = ModelLoaderFactory.create_loader(
        model_name,
        {
            "model_loader": loader_name,
            "remote_inference_url": f"https://{loader_name}.modal.run",
            **(
                {"voice_detection_url": "https://clap-embed.modal.run"}
                if loader_name == "whisper"
                else {}
            ),
        },
    )

    model, _ = loader.load_model()

    assert model.session.headers["Authorization"] == f"Bearer {token}"
    if loader_name == "whisper":
        assert dict(loader._voice_headers) == {"Authorization": f"Bearer {token}"}


def test_remote_model_cache_isolates_custom_credentials():
    from cogniverse_core.common.models import model_loaders

    model_loaders._model_cache.clear()
    base_config = {
        "model_loader": "colbert",
        "remote_inference_url": "http://colbert.internal:8000",
    }
    first, _ = model_loaders.get_or_load_model(
        "lightonai/LateOn",
        {**base_config, "remote_inference_api_key": "first-key"},
    )
    second, _ = model_loaders.get_or_load_model(
        "lightonai/LateOn",
        {**base_config, "remote_inference_api_key": "second-key"},
    )

    assert first is not second
    assert first.session.headers["Authorization"] == "Bearer first-key"
    assert second.session.headers["Authorization"] == "Bearer second-key"
    cache_keys = " ".join(model_loaders._model_cache)
    assert "first-key" not in cache_keys
    assert "second-key" not in cache_keys


@pytest.fixture
def emptied_model_cache():
    """The process-wide model cache, emptied for the test and emptied of the
    test's stand-in clients after it."""
    held = list(model_loaders._model_cache.items())
    model_loaders._model_cache.clear()
    yield model_loaders._model_cache
    model_loaders._model_cache.clear()
    model_loaders._model_cache.update(held)


def test_remote_model_cache_is_bounded_lru_and_closes_evicted_client(
    monkeypatch, emptied_model_cache
):
    from cogniverse_core.common.models import model_loaders

    class Client:
        def __init__(self, endpoint):
            self.endpoint = endpoint
            self.close_calls = 0

        def _close(self):
            self.close_calls += 1

    class Loader:
        def __init__(self, client):
            self.client = client

        def load_model(self):
            return self.client, None

    clients = {}

    def create_loader(name, config, logger=None, *, _resolved_headers=None):
        client = Client(config["remote_inference_url"])
        clients[client.endpoint] = client
        return Loader(client)

    monkeypatch.setattr(model_loaders, "_MODEL_CACHE_CAPACITY", 2)
    monkeypatch.setattr(
        model_loaders.ModelLoaderFactory,
        "create_loader",
        staticmethod(create_loader),
    )
    model_loaders._model_cache.clear()

    configs = [
        {
            "model_loader": "colbert",
            "remote_inference_url": f"http://embed-{index}:8000",
            "remote_inference_api_key": f"key-{index}",
        }
        for index in range(3)
    ]
    first, _ = model_loaders.get_or_load_model("lightonai/LateOn", configs[0])
    second, _ = model_loaders.get_or_load_model("lightonai/LateOn", configs[1])
    assert model_loaders.get_or_load_model("lightonai/LateOn", configs[0])[0] is first
    third, _ = model_loaders.get_or_load_model("lightonai/LateOn", configs[2])

    assert len(model_loaders._model_cache) == 2
    assert list(model_loaders._model_cache.values()) == [(first, None), (third, None)]
    assert first.close_calls == 0
    assert second.close_calls == 1
    assert third.close_calls == 0


def test_remote_model_cache_restores_old_entry_when_eviction_close_fails(
    monkeypatch, emptied_model_cache
):
    from cogniverse_core.common.models import model_loaders

    class Client:
        def __init__(self, endpoint, *, fail_close=False):
            self.endpoint = endpoint
            self.fail_close = fail_close
            self.close_calls = 0

        def _close(self):
            self.close_calls += 1
            if self.fail_close:
                raise OSError("controlled close failure")

    class Loader:
        def __init__(self, client):
            self.client = client

        def load_model(self):
            return self.client, None

    created = []

    def create_loader(name, config, logger=None, *, _resolved_headers=None):
        client = Client(
            config["remote_inference_url"],
            fail_close=not created,
        )
        created.append(client)
        return Loader(client)

    monkeypatch.setattr(model_loaders, "_MODEL_CACHE_CAPACITY", 1)
    monkeypatch.setattr(
        model_loaders.ModelLoaderFactory,
        "create_loader",
        staticmethod(create_loader),
    )
    model_loaders._model_cache.clear()
    base = {"model_loader": "colbert"}
    first, _ = model_loaders.get_or_load_model(
        "lightonai/LateOn",
        {**base, "remote_inference_url": "http://embed-first:8000"},
    )

    with pytest.raises(
        RuntimeError,
        match="model cache eviction failed.*controlled close failure",
    ):
        model_loaders.get_or_load_model(
            "lightonai/LateOn",
            {**base, "remote_inference_url": "http://embed-second:8000"},
        )

    assert list(model_loaders._model_cache.values()) == [(first, None)]
    assert created[0].close_calls == 1
    assert created[1].close_calls == 1


def test_gliner_cache_is_bounded_lru_and_closes_evicted_client(monkeypatch):
    from cogniverse_core.common.models import model_loaders

    class Client:
        def __init__(self, url, model_name, **kwargs):
            self.url = url
            self.close_calls = 0

        def _close(self):
            self.close_calls += 1

    monkeypatch.setattr(model_loaders, "_GLINER_CACHE_CAPACITY", 2)
    monkeypatch.setattr(model_loaders, "RemoteGlinerClient", Client)
    model_loaders._gliner_cache.clear()

    first = model_loaders.get_or_load_gliner(
        "urchade/gliner_large-v2.1", inference_url="http://gliner-first:8080"
    )
    second = model_loaders.get_or_load_gliner(
        "urchade/gliner_large-v2.1", inference_url="http://gliner-second:8080"
    )
    assert (
        model_loaders.get_or_load_gliner(
            "urchade/gliner_large-v2.1", inference_url="http://gliner-first:8080"
        )
        is first
    )
    third = model_loaders.get_or_load_gliner(
        "urchade/gliner_large-v2.1", inference_url="http://gliner-third:8080"
    )

    assert len(model_loaders._gliner_cache) == 2
    assert list(model_loaders._gliner_cache.values()) == [first, third]
    assert first.close_calls == 0
    assert second.close_calls == 1
    assert third.close_calls == 0


def test_gliner_cache_and_client_share_one_credential_snapshot(monkeypatch):
    from cogniverse_core.common.models import model_loaders

    resolved = iter(
        [
            {"Authorization": "Bearer first-key"},
            {"Authorization": "Bearer second-key"},
        ]
    )
    monkeypatch.setattr(
        model_loaders,
        "_resolved_inference_headers",
        lambda endpoint_url, api_key: next(resolved),
    )
    model_loaders._gliner_cache.clear()

    client = model_loaders.get_or_load_gliner(
        "urchade/gliner_large-v2.1",
        inference_url="https://gliner.modal.run",
    )

    assert client._session.headers["Authorization"] == "Bearer first-key"
    assert next(resolved) == {"Authorization": "Bearer second-key"}


class _PoolingResponse:
    def __init__(self, payload, error=None):
        self._payload = payload
        self._error = error

    def raise_for_status(self):
        if self._error is not None:
            raise self._error

    def json(self):
        return self._payload


def _remote_lateon():
    from cogniverse_core.common.models.model_loaders import RemoteColBERTLoader

    wrapper, processor = RemoteColBERTLoader(
        model_name="lightonai/LateOn",
        config={"remote_inference_url": "http://lateon.test:8000"},
    ).load_model()
    assert processor is None
    return wrapper


@pytest.mark.unit
def test_remote_lateon_queries_send_raw_text_with_is_query():
    wrapper = _remote_lateon()
    requests_seen = []

    class Session:
        def post(self, url, *, json, timeout):
            requests_seen.append((url, json, timeout))
            return _PoolingResponse(
                {
                    "object": "list",
                    "model": "lightonai/LateOn",
                    "data": [
                        {
                            "object": "pooling",
                            "index": index,
                            "data": [[float(index)] * 128] * 32,
                        }
                        for index, _ in enumerate(json["input"])
                    ],
                }
            )

    wrapper.session = Session()
    result = wrapper.encode(["first query", "second query"], is_query=True)

    assert requests_seen == [
        (
            "http://lateon.test:8000/pooling",
            {
                "input": ["first query", "second query"],
                "model": "lightonai/LateOn",
                "is_query": True,
            },
            model_loaders.QUERY_ENCODE_TIMEOUT_S,
        )
    ]
    assert [matrix.dtype for matrix in result] == [np.float32, np.float32]
    assert [matrix.tolist() for matrix in result] == [
        [[0.0] * 128] * 32,
        [[1.0] * 128] * 32,
    ]


@pytest.mark.unit
def test_remote_lateon_documents_send_unprefixed_text_and_keep_all_rows():
    """The PyLate service applies the document marker and punctuation
    skiplist itself; the client must send the raw text (no ``[D] `` prefix,
    ``is_query`` false) and return the matrix without dropping rows."""
    wrapper = _remote_lateon()
    requests_seen = []

    class Session:
        def post(self, url, *, json, timeout):
            requests_seen.append((json, timeout))
            return _PoolingResponse(
                {
                    "object": "list",
                    "model": "lightonai/LateOn",
                    "data": [
                        {"object": "pooling", "index": 0, "data": [[0.25] * 128] * 7}
                    ],
                }
            )

    wrapper.session = Session()
    result = wrapper.encode(["Vespa stores token embeddings."], is_query=False)

    assert requests_seen == [
        (
            {
                "input": ["Vespa stores token embeddings."],
                "model": "lightonai/LateOn",
                "is_query": False,
            },
            model_loaders.DOCUMENT_ENCODE_TIMEOUT_S,
        )
    ]
    assert [matrix.tolist() for matrix in result] == [[[0.25] * 128] * 7]


@pytest.mark.unit
def test_remote_lateon_holds_a_long_document_as_compact_arrays():
    """96 windows of 100 tokens are 4.7 MB of float32. The encoder holds that
    and little more: as Python floats the same vectors take 8 times as much,
    which for a 1.3 million character file is 1.5 GB in a 2 GB worker."""
    import gc
    import tracemalloc

    wrapper = _remote_lateon()

    class Session:
        def post(self, url, *, json, timeout):
            return _PoolingResponse(
                {
                    "object": "list",
                    "model": "lightonai/LateOn",
                    "data": [
                        {
                            "object": "pooling",
                            "index": index,
                            "data": [
                                [float(int(text) + token + dim) for dim in range(128)]
                                for token in range(100)
                            ],
                        }
                        for index, text in enumerate(json["input"])
                    ],
                }
            )

    wrapper.session = Session()
    windows = [str(1000 * i) for i in range(96)]
    tracemalloc.start()
    try:
        result = wrapper.encode(windows, is_query=False)
        gc.collect()
        held, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    vectors = 96 * 100 * 128 * 4
    assert sum(matrix.nbytes for matrix in result) == vectors
    assert held < 1.2 * vectors
    assert [
        (matrix.shape, float(matrix[0, 0]), float(matrix[-1, -1])) for matrix in result
    ] == [((100, 128), 1000.0 * i, 1000.0 * i + 226) for i in range(96)]


@pytest.mark.unit
def test_remote_lateon_concurrent_queries_keep_their_batches_isolated():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock

    wrapper = _remote_lateon()
    barrier = Barrier(2)
    payloads = []
    payload_lock = Lock()

    class Session:
        def post(self, url, *, json, timeout):
            barrier.wait(timeout=3)
            with payload_lock:
                payloads.append(json)
            value = float(len(json["input"][0]))
            return _PoolingResponse(
                {
                    "object": "list",
                    "model": "lightonai/LateOn",
                    "data": [
                        {"object": "pooling", "index": 0, "data": [[value] * 4] * 2}
                    ],
                }
            )

    wrapper.session = Session()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = tuple(
            pool.map(
                lambda text: wrapper.encode([text], is_query=True)[0],
                ("first query", "second query"),
            )
        )

    assert first.tolist() == [[float(len("first query"))] * 4] * 2
    assert second.tolist() == [[float(len("second query"))] * 4] * 2
    assert sorted(payloads, key=lambda payload: payload["input"][0]) == [
        {
            "input": ["first query"],
            "model": "lightonai/LateOn",
            "is_query": True,
        },
        {
            "input": ["second query"],
            "model": "lightonai/LateOn",
            "is_query": True,
        },
    ]


@pytest.mark.unit
def test_remote_lateon_pooling_failure_has_model_and_endpoint_context():
    import requests

    wrapper = _remote_lateon()

    class Session:
        def post(self, url, *, json, timeout):
            return _PoolingResponse(
                {},
                requests.HTTPError("503 Service Unavailable"),
            )

    wrapper.session = Session()

    with pytest.raises(
        RuntimeError,
        match=(
            "remote ColBERT pooling failed for model 'lightonai/LateOn' "
            "at http://lateon.test:8000"
        ),
    ):
        wrapper.encode(["first query"], is_query=True)


@pytest.mark.unit
def test_remote_lateon_embedding_count_mismatch_names_counts():
    wrapper = _remote_lateon()

    class Session:
        def post(self, url, *, json, timeout):
            return _PoolingResponse(
                {
                    "object": "list",
                    "model": "lightonai/LateOn",
                    "data": [
                        {"object": "pooling", "index": 0, "data": [[0.5] * 4]},
                        {"object": "pooling", "index": 1, "data": [[0.5] * 4]},
                    ],
                }
            )

    wrapper.session = Session()

    with pytest.raises(
        RuntimeError,
        match=(
            "remote ColBERT pooling returned 2 embeddings for 1 inputs "
            "from model 'lightonai/LateOn' at http://lateon.test:8000"
        ),
    ):
        wrapper.encode(["only one text"], is_query=False)


@pytest.mark.unit
def test_remote_lateon_non_list_embedding_is_rejected():
    wrapper = _remote_lateon()

    class Session:
        def post(self, url, *, json, timeout):
            return _PoolingResponse(
                {
                    "object": "list",
                    "model": "lightonai/LateOn",
                    "data": [{"object": "pooling", "index": 0, "data": "corrupt"}],
                }
            )

    wrapper.session = Session()

    with pytest.raises(
        RuntimeError,
        match=(
            "remote ColBERT pooling returned a non-list embedding for "
            "model 'lightonai/LateOn' at http://lateon.test:8000"
        ),
    ):
        wrapper.encode(["a document"], is_query=False)


def _dead_port() -> int:
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _remote_lateon_at(url: str):
    from cogniverse_core.common.models.model_loaders import RemoteColBERTLoader

    wrapper, processor = RemoteColBERTLoader(
        model_name="lightonai/LateOn",
        config={"remote_inference_url": url},
    ).load_model()
    assert processor is None
    return wrapper


@pytest.mark.unit
def test_remote_lateon_unreachable_sidecar_raises_service_unavailable():
    import requests

    from cogniverse_foundation.config.inference_service import (
        InferenceServiceUnavailableError,
    )

    port = _dead_port()
    wrapper = _remote_lateon_at(f"http://127.0.0.1:{port}")

    with pytest.raises(InferenceServiceUnavailableError) as excinfo:
        wrapper.encode(["first query"], is_query=True)

    exc = excinfo.value
    assert exc.service == "colbert_pooling"
    assert str(exc) == (
        "remote ColBERT pooling sidecar unreachable for model "
        f"'lightonai/LateOn' at http://127.0.0.1:{port}"
    )
    assert isinstance(exc.__cause__, requests.ConnectionError)


@pytest.mark.unit
def test_remote_lateon_http_error_is_not_service_unavailable():
    import requests

    from cogniverse_foundation.config.inference_service import (
        InferenceServiceUnavailableError,
    )

    wrapper = _remote_lateon()

    class Session:
        def post(self, url, *, json, timeout):
            return _PoolingResponse(
                {},
                requests.HTTPError("400 Bad Request"),
            )

    wrapper.session = Session()

    with pytest.raises(RuntimeError) as excinfo:
        wrapper.encode(["first query"], is_query=True)

    assert not isinstance(excinfo.value, InferenceServiceUnavailableError)
    assert str(excinfo.value) == (
        "remote ColBERT pooling failed for model 'lightonai/LateOn' "
        "at http://lateon.test:8000"
    )


@pytest.mark.unit
def test_remote_lateon_unreachable_sidecar_concurrent_encodes_all_raise():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from cogniverse_foundation.config.inference_service import (
        InferenceServiceUnavailableError,
    )

    port = _dead_port()
    wrapper = _remote_lateon_at(f"http://127.0.0.1:{port}")
    barrier = threading.Barrier(4)

    def encode_after_barrier(text: str) -> Exception:
        barrier.wait(timeout=5)
        try:
            wrapper.encode([text], is_query=True)
        except Exception as exc:
            return exc
        raise AssertionError("encode against a dead port must raise")

    with ThreadPoolExecutor(max_workers=4) as pool:
        errors = list(pool.map(encode_after_barrier, ["a", "b", "c", "d"]))

    assert [type(e) for e in errors] == [InferenceServiceUnavailableError] * 4


@pytest.mark.unit
@pytest.mark.parametrize(
    "model_name,processor_revision",
    [
        ("vidore/colsmol-500m", "1aa9325cba7ed2b3b9b97ede4d55026322504902"),
        ("vidore/colpali-v1.3", None),
    ],
)
def test_colpali_processor_loads_its_pinned_revision(
    monkeypatch, model_name, processor_revision
):
    import colpali_engine.models as cem

    calls = []

    class _Model:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append(("model", name, kwargs))
            return _Model()

        def eval(self):
            return self

    class _Processor:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append(("processor", name, kwargs))
            return _Processor()

    monkeypatch.setattr(cem, "ColIdefics3", _Model, raising=False)
    monkeypatch.setattr(cem, "ColIdefics3Processor", _Processor, raising=False)

    loader = ColPaliModelLoader(
        model_name=model_name,
        config={"device": "cpu", "model_loader": "colpali"},
    )
    loader.load_model()

    assert [(kind, name) for kind, name, _ in calls] == [
        ("model", model_name),
        ("processor", model_name),
    ]
    assert set(calls[0][2]) == {"dtype"}
    assert calls[1][2] == {"revision": processor_revision}


GLICLASS_MODEL = "knowledgator/gliclass-v4-edge"
ROUTER_LABELS = {
    "video": "Videos: recordings with motion over time",
    "image": "Photos and images: single still pictures",
}
# The served sidecar's answer for these two texts (recorded shape).
GLICLASS_PREDICTIONS = [
    {"video": 0.945, "image": 0.055},
    {"video": 0.042, "image": 0.958},
]


def _gliclass_answers(answers, model=GLICLASS_MODEL):
    """The service's reply holding ``answers``, ``(predictions, adapter_id)``
    per question."""
    import json

    return json.dumps(
        {
            "answers": [
                {"predictions": predictions, "adapter_id": adapter_id}
                for predictions, adapter_id in answers
            ],
            "model": model,
            "model_revision": "885af1af8a07edf4ed34df83ca0d995ed8201283",
        }
    ).encode()


def _gliclass_answer(adapter_id=None, predictions=None, model=GLICLASS_MODEL):
    return _gliclass_answers(
        [(GLICLASS_PREDICTIONS if predictions is None else predictions, adapter_id)],
        model,
    )


def _serve_gliclass_dropping(dropped):
    """A keep-alive router service that reads request ``n`` and closes its
    connection without a reply when ``dropped(n)``, else answers each text
    with the number in it. Returns the server, its url and the texts of every
    request it read."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    read = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                number = len(read)
                read.append(body["queries"])
            if dropped(number):
                self.close_connection = True
                return
            reply = _gliclass_answer(
                predictions=[
                    {"video": float(text), "image": 0.0} for text in body["queries"]
                ]
            )
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", read


class TestARouterConnectionClosedWhileIdle:
    """The service closes a kept-alive connection as the next request goes
    out on it: that request was never answered, and is sent once more."""

    def test_the_request_is_sent_again_and_answered(self):
        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        server, url, read = _serve_gliclass_dropping(lambda number: number == 1)
        try:
            client = RemoteGliclassClient(url, GLICLASS_MODEL)
            answers = [
                client.classify([text], "Which collection?", ROUTER_LABELS)
                for text in ("1", "2")
            ]
        finally:
            server.shutdown()

        assert read == [["1"], ["2"], ["2"]]
        assert answers == [
            [{"video": 1.0, "image": 0.0}],
            [{"video": 2.0, "image": 0.0}],
        ]

    def test_a_service_that_keeps_closing_raises_after_the_second_request(self):
        import requests

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        server, url, read = _serve_gliclass_dropping(lambda number: True)
        try:
            with pytest.raises(requests.ConnectionError):
                RemoteGliclassClient(url, GLICLASS_MODEL).classify(
                    ["1"], "Which collection?", ROUTER_LABELS
                )
        finally:
            server.shutdown()

        assert read == [["1"], ["1"]]

    def test_a_request_that_timed_out_is_not_sent_again(self):
        import threading

        import requests

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        release = threading.Event()
        server, url, read = _serve_gliclass_dropping(lambda number: release.wait(10))
        try:
            with pytest.raises(requests.ReadTimeout):
                RemoteGliclassClient(url, GLICLASS_MODEL, timeout=0.3).classify(
                    ["1"], "Which collection?", ROUTER_LABELS
                )
        finally:
            release.set()
            server.shutdown()

        assert read == [["1"]]

    def test_requests_dropped_together_each_get_their_own_answer(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        count = 8
        together = threading.Barrier(count)

        def dropped(number):
            if number >= count:
                return False
            together.wait(timeout=20)
            return True

        server, url, read = _serve_gliclass_dropping(dropped)
        texts = [str(number) for number in range(count)]
        try:
            client = RemoteGliclassClient(url, GLICLASS_MODEL)
            with ThreadPoolExecutor(count) as pool:
                answers = list(
                    pool.map(
                        lambda text: client.classify(
                            [text], "Which collection?", ROUTER_LABELS
                        ),
                        texts,
                    )
                )
        finally:
            server.shutdown()

        assert answers == [[{"video": float(text), "image": 0.0}] for text in texts]
        assert sorted(read) == sorted([[text] for text in texts] * 2)


class _ClosingEndpoint:
    """A keep-alive model endpoint on a real socket. It reads request ``n``
    and then does what ``act(n)`` names: ``"answer"`` replies with the JSON it
    read, ``"close"`` ends the connection without a reply, ``"cut"`` ends it
    after the reply's headers and half its body. ``read`` holds, per request
    in arrival order, the client's port and the JSON it sent."""

    def __init__(self, act):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.read: list[tuple[int, dict]] = []
        lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    number = len(owner.read)
                    owner.read.append((self.client_address[1], body))
                action = act(number)
                if action == "close":
                    self.close_connection = True
                    return
                reply = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                if action == "cut":
                    self.wfile.write(reply[: len(reply) // 2])
                    self.close_connection = True
                    return
                self.wfile.write(reply)

            def log_message(self, *args):
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1/embeddings"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()

    def sent(self) -> list[dict]:
        return [body for _, body in self.read]

    def ports(self) -> list[int]:
        return [port for port, _ in self.read]


class TestAModelConnectionClosedWhileIdle:
    """A model endpoint ends a kept-alive connection as the next request goes
    out on it. That request was never answered: it is sent once more, on a new
    connection. Nothing else is sent twice."""

    def test_the_request_is_sent_once_more_on_a_new_connection(self):
        from cogniverse_core.common.models.model_loaders import inference_session

        with _ClosingEndpoint(lambda n: "close" if n == 1 else "answer") as endpoint:
            session = inference_session()
            answers = [
                session.post(endpoint.url, json={"input": text}, timeout=5).json()
                for text in ("first", "second")
            ]
            session.close()

        assert answers == [{"input": "first"}, {"input": "second"}]
        assert endpoint.sent() == [
            {"input": "first"},
            {"input": "second"},
            {"input": "second"},
        ]
        kept_alive, closed, resent = endpoint.ports()
        assert closed == kept_alive
        assert resent != closed

    def test_an_endpoint_that_closes_both_sends_raises_naming_itself(self):
        from cogniverse_core.common.models.model_loaders import inference_session

        with _ClosingEndpoint(lambda n: "close") as endpoint:
            session = inference_session()
            with pytest.raises(requests.ConnectionError) as raised:
                session.post(endpoint.url, json={"input": "first"}, timeout=5)
            session.close()

        assert str(raised.value) == (
            f"{endpoint.url} closed the connection without a reply to both sends "
            "of one request: ('Connection aborted.', RemoteDisconnected('Remote "
            "end closed connection without response'))"
        )
        assert endpoint.sent() == [{"input": "first"}, {"input": "first"}]

    def test_a_request_that_timed_out_is_not_sent_again(self):
        import threading

        from cogniverse_core.common.models.model_loaders import inference_session

        release = threading.Event()

        def hold(number):
            release.wait(10)
            return "answer"

        with _ClosingEndpoint(hold) as endpoint:
            session = inference_session()
            try:
                with pytest.raises(requests.ReadTimeout) as raised:
                    session.post(endpoint.url, json={"input": "slow"}, timeout=0.3)
            finally:
                release.set()
            session.close()

        assert str(raised.value) == (
            f"HTTPConnectionPool(host='127.0.0.1', port={endpoint.port}): Read "
            "timed out. "
            "(read timeout=0.3)"
        )
        assert endpoint.sent() == [{"input": "slow"}]

    def test_a_reply_cut_short_is_not_sent_again(self):
        from cogniverse_core.common.models.model_loaders import inference_session

        with _ClosingEndpoint(lambda n: "cut") as endpoint:
            session = inference_session()
            with pytest.raises(requests.exceptions.ChunkedEncodingError):
                session.post(endpoint.url, json={"input": "first"}, timeout=5)
            session.close()

        assert endpoint.sent() == [{"input": "first"}]

    def test_a_refused_connection_is_not_sent_again(self, monkeypatch):
        import socket

        from requests.adapters import HTTPAdapter

        from cogniverse_core.common.models.model_loaders import inference_session

        attempts = []
        attempt = HTTPAdapter.send

        def counted(adapter, request, *args, **kwargs):
            attempts.append(request.url)
            return attempt(adapter, request, *args, **kwargs)

        monkeypatch.setattr(HTTPAdapter, "send", counted)
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            port = unused.getsockname()[1]
        url = f"http://127.0.0.1:{port}/v1/embeddings"
        session = inference_session()
        with pytest.raises(requests.ConnectionError) as raised:
            session.post(url, json={"input": "first"}, timeout=5)
        session.close()

        assert str(raised.value) == (
            f"HTTPConnectionPool(host='127.0.0.1', port={port}): Max retries "
            "exceeded with url: /v1/embeddings (Caused by NewConnectionError("
            f"\"HTTPConnection(host='127.0.0.1', port={port}): Failed to establish "
            'a new connection: [Errno 111] Connection refused"))'
        )
        assert attempts == [url]

    def test_requests_closed_together_are_each_answered_once(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from cogniverse_core.common.models.model_loaders import inference_session

        count = 8
        warm = threading.Barrier(count)
        together = threading.Barrier(count)

        def act(number):
            if number < count:
                warm.wait(timeout=20)
                return "answer"
            if number < 2 * count:
                together.wait(timeout=20)
                return "close"
            return "answer"

        def ask(session, url, text):
            return session.post(url, json={"input": text}, timeout=20).json()

        texts = [f"text {number}" for number in range(count)]
        with _ClosingEndpoint(act) as endpoint:
            session = inference_session()
            with ThreadPoolExecutor(count) as pool:
                warmed = list(
                    pool.map(lambda text: ask(session, endpoint.url, text), texts)
                )
                answers = list(
                    pool.map(lambda text: ask(session, endpoint.url, text), texts)
                )
            session.close()

        expected = [{"input": text} for text in texts]
        assert warmed == expected
        assert answers == expected
        sent = endpoint.sent()
        by_text = sorted(sent, key=lambda body: body["input"])
        assert by_text == sorted(expected * 3, key=lambda body: body["input"])
        ports = endpoint.ports()
        kept_alive = set(ports[:count])
        assert len(kept_alive) == count
        assert set(ports[count : 2 * count]) == kept_alive
        assert len(set(ports[2 * count :])) == count
        assert set(ports[2 * count :]).isdisjoint(kept_alive)

    def test_a_page_query_encode_is_answered_after_the_close(self):
        """The page embedder's client, which makes one attempt per query."""
        from cogniverse_core.common.models.model_loaders import (
            PPLX_PAGE_SERVICE,
            RemoteInferenceClient,
        )
        from cogniverse_foundation.inference_specs import (
            get_inference_service_spec,
        )

        dimension = get_inference_service_spec(PPLX_PAGE_SERVICE).output_dimension
        vector = [0.5] * dimension
        read = []

        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                read.append(body["input"])
                if len(read) == 2:
                    self.close_connection = True
                    return
                reply = json.dumps(
                    {"data": [{"index": 0, "embedding": vector}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            client = RemoteInferenceClient(
                f"http://127.0.0.1:{server.server_address[1]}"
            )
            encoded = [
                client.embed_texts(
                    [query], service=PPLX_PAGE_SERVICE, timeout=5, retried=False
                ).tolist()
                for query in ("harbour", "ferry")
            ]
        finally:
            server.shutdown()
            server.server_close()

        assert encoded == [[vector], [vector]]
        assert read == [["harbour"], ["ferry"], ["ferry"]]


def _model_endpoint_sessions():
    """Every pooled session a model client of this package opens, by client."""
    from cogniverse_core.common.models.model_loaders import (
        RemoteClapClient,
        RemoteColBERTLoader,
        RemoteGliclassClient,
        RemoteGlinerClient,
        RemoteInferenceClient,
        RemoteWhisperLoader,
    )
    from cogniverse_core.common.models.semantic_embedder import RemoteOpenAIEmbedder

    url = "http://model.test:8000"
    colbert, _ = RemoteColBERTLoader(
        model_name="lightonai/LateOn", config={"remote_inference_url": url}
    ).load_model()
    whisper, _ = RemoteWhisperLoader(
        model_name="openai/whisper-large-v3-turbo",
        config={"remote_inference_url": url, "voice_detection_url": url},
    ).load_model()
    return {
        "RemoteInferenceClient": RemoteInferenceClient(url).session,
        "RemoteColBERTLoader": colbert.session,
        "RemoteWhisperLoader": whisper.session,
        "RemoteClapClient": RemoteClapClient(url)._session,
        "RemoteGlinerClient": RemoteGlinerClient(url, "gliner_large-v2.1")._session,
        "RemoteGliclassClient": RemoteGliclassClient(url, GLICLASS_MODEL)._session,
        "RemoteOpenAIEmbedder": RemoteOpenAIEmbedder(url, "model")._session,
    }


def test_every_model_client_sends_through_the_resending_transport():
    from cogniverse_core.common.models.model_loaders import ResendOnClosedConnection

    transports = {
        client: [
            type(session.get_adapter(f"{scheme}://model.test:8000/v1/embeddings"))
            for scheme in ("http", "https")
        ]
        for client, session in _model_endpoint_sessions().items()
    }

    assert transports == {
        client: [ResendOnClosedConnection, ResendOnClosedConnection]
        for client in (
            "RemoteInferenceClient",
            "RemoteColBERTLoader",
            "RemoteWhisperLoader",
            "RemoteClapClient",
            "RemoteGlinerClient",
            "RemoteGliclassClient",
            "RemoteOpenAIEmbedder",
        )
    }


def test_no_model_client_opens_a_session_outside_the_resending_transport():
    """A client added to these modules with its own ``requests.Session()``
    would send on a closed kept-alive connection once and fail."""
    import inspect

    from cogniverse_core.common.models import model_loaders, semantic_embedder

    assert _bare_sessions(
        "import requests\n"
        "def a():\n    return requests.Session()\n"
        "def inference_session():\n    return requests.Session()\n"
        "class B:\n    def __init__(self):\n        self.s = requests.Session()\n"
    ) == ["a", "__init__"]
    assert {
        module.__name__: _bare_sessions(inspect.getsource(module))
        for module in (model_loaders, semantic_embedder)
    } == {model_loaders.__name__: [], semantic_embedder.__name__: []}


def _bare_sessions(source: str) -> list[str]:
    """The functions of ``source``, other than ``inference_session``, that
    call ``requests.Session()``."""
    import ast

    found = []
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if function.name == "inference_session":
            continue
        for node in ast.walk(function):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "Session"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "requests"
            ):
                found.append(function.name)
    return found


class TestRemoteGliclassClientHTTPContract:
    """Exercise RemoteGliclassClient against a real sidecar-shaped HTTP server."""

    TEXTS = ["search: man lifting", "search: a yellow t"]

    def test_scores_round_trip_with_the_exact_request(self):
        import json

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        seen = {}

        def handler(path, body, authorization):
            seen.update(path=path, payload=json.loads(body), auth=authorization)
            return 200, _gliclass_answer()

        server, url = _serve_sidecar(handler)
        try:
            scores = RemoteGliclassClient(url, GLICLASS_MODEL).classify(
                self.TEXTS, "Which collection?", ROUTER_LABELS
            )
        finally:
            server.shutdown()

        assert seen == {
            "path": "/classify",
            "payload": {
                "queries": self.TEXTS,
                "questions": [
                    {
                        "instruction": "Which collection?",
                        "labels": ROUTER_LABELS,
                        "adapter": None,
                    }
                ],
                "model": GLICLASS_MODEL,
            },
            "auth": None,
        }
        assert scores == GLICLASS_PREDICTIONS

    STEPS_LABELS = {"one": "One search", "several": "Several steps"}
    STEPS_PREDICTIONS = [
        {"one": 0.9, "several": 0.1},
        {"one": 0.2, "several": 0.8},
    ]

    def test_two_questions_go_in_one_request_and_come_back_in_order(self):
        import json

        from cogniverse_core.common.models.model_loaders import (
            GliclassQuestion,
            RemoteGliclassClient,
        )

        seen = []

        def handler(path, body, authorization):
            seen.append(json.loads(body))
            return 200, _gliclass_answers(
                [(GLICLASS_PREDICTIONS, "tenant-a-v3"), (self.STEPS_PREDICTIONS, None)]
            )

        server, url = _serve_sidecar(handler)
        try:
            answers = RemoteGliclassClient(url, GLICLASS_MODEL).classify_questions(
                self.TEXTS,
                [
                    GliclassQuestion(
                        "Which collection?",
                        ROUTER_LABELS,
                        ("tenant-a-v3", "s3://router-adapters/tenant-a/v3"),
                    ),
                    GliclassQuestion("One or several?", self.STEPS_LABELS),
                ],
            )
        finally:
            server.shutdown()

        assert seen == [
            {
                "queries": self.TEXTS,
                "questions": [
                    {
                        "instruction": "Which collection?",
                        "labels": ROUTER_LABELS,
                        "adapter": {
                            "id": "tenant-a-v3",
                            "uri": "s3://router-adapters/tenant-a/v3",
                        },
                    },
                    {
                        "instruction": "One or several?",
                        "labels": self.STEPS_LABELS,
                        "adapter": None,
                    },
                ],
                "model": GLICLASS_MODEL,
            }
        ]
        assert answers == [GLICLASS_PREDICTIONS, self.STEPS_PREDICTIONS]

    def test_a_long_list_carries_every_question_in_each_request(self):
        import json

        from cogniverse_core.common.models.model_loaders import (
            GliclassQuestion,
            RemoteGliclassClient,
        )

        texts = [f"search: query {i}" for i in range(17)]
        seen = []

        def handler(path, body, authorization):
            request = json.loads(body)
            seen.append(
                (request["queries"], [q["instruction"] for q in request["questions"]])
            )
            positions = [int(q.rsplit(" ", 1)[1]) for q in request["queries"]]
            return 200, _gliclass_answers(
                [
                    ([{"video": i / 100, "image": 0.5} for i in positions], None),
                    ([{"one": 0.5, "several": i / 100} for i in positions], None),
                ]
            )

        server, url = _serve_sidecar(handler)
        try:
            answers = RemoteGliclassClient(url, GLICLASS_MODEL).classify_questions(
                texts,
                [
                    GliclassQuestion("Which collection?", ROUTER_LABELS),
                    GliclassQuestion("One or several?", self.STEPS_LABELS),
                ],
            )
        finally:
            server.shutdown()

        both = ["Which collection?", "One or several?"]
        assert seen == [(texts[0:16], both), (texts[16:17], both)]
        assert answers == [
            [{"video": i / 100, "image": 0.5} for i in range(17)],
            [{"one": 0.5, "several": i / 100} for i in range(17)],
        ]

    def test_a_questions_own_texts_travel_with_it_and_split_with_the_requests(self):
        import json

        from cogniverse_core.common.models.model_loaders import (
            GliclassQuestion,
            RemoteGliclassClient,
        )

        # The request's texts fit one request; the question's own are 1500
        # characters each, so the third would make 4500 and starts a second.
        texts = [f"search: query {i}" for i in range(3)]
        typed = [f"{i} ".ljust(1500, "x") for i in range(3)]
        seen = []

        def handler(path, body, authorization):
            request = json.loads(body)
            seen.append(request)
            positions = [int(q.rsplit(" ", 1)[1]) for q in request["queries"]]
            return 200, _gliclass_answers(
                [
                    ([{"video": i / 100, "image": 0.5} for i in positions], None),
                    ([{"one": 0.5, "several": i / 100} for i in positions], None),
                ]
            )

        server, url = _serve_sidecar(handler)
        try:
            answers = RemoteGliclassClient(url, GLICLASS_MODEL).classify_questions(
                texts,
                [
                    GliclassQuestion("Which collection?", ROUTER_LABELS),
                    GliclassQuestion("One or several?", self.STEPS_LABELS, None, typed),
                ],
            )
        finally:
            server.shutdown()

        def request(positions):
            return {
                "queries": [texts[i] for i in positions],
                "questions": [
                    {
                        "instruction": "Which collection?",
                        "labels": ROUTER_LABELS,
                        "adapter": None,
                    },
                    {
                        "instruction": "One or several?",
                        "labels": self.STEPS_LABELS,
                        "adapter": None,
                        "queries": [typed[i] for i in positions],
                    },
                ],
                "model": GLICLASS_MODEL,
            }

        assert seen == [request([0, 1]), request([2])]
        assert answers == [
            [{"video": i / 100, "image": 0.5} for i in range(3)],
            [{"one": 0.5, "several": i / 100} for i in range(3)],
        ]

    def test_a_question_without_a_text_for_each_of_the_requests_is_refused(self):
        from cogniverse_core.common.models.model_loaders import (
            GliclassQuestion,
            RemoteGliclassClient,
        )

        calls = []

        def handler(path, body, authorization):
            calls.append(body)
            return 200, _gliclass_answer()

        server, url = _serve_sidecar(handler)
        try:
            with pytest.raises(ValueError) as refused:
                RemoteGliclassClient(url, GLICLASS_MODEL).classify_questions(
                    self.TEXTS,
                    [
                        GliclassQuestion("Which collection?", ROUTER_LABELS),
                        GliclassQuestion(
                            "One or several?", self.STEPS_LABELS, None, ["man lifting"]
                        ),
                    ],
                )
        finally:
            server.shutdown()

        assert str(refused.value) == "Question 1 holds 1 texts, not the request's 2"
        assert calls == []

    def test_long_texts_go_in_requests_under_the_character_limit(self):
        import json

        from cogniverse_core.common.models.model_loaders import (
            GLICLASS_MAX_CHARS_PER_REQUEST,
            RemoteGliclassClient,
        )

        assert GLICLASS_MAX_CHARS_PER_REQUEST == 4000
        # 1500 + 1500 fit one request; the third would make 4500; the 4001
        # one goes alone; the last two fit together again.
        lengths = [1500, 1500, 1500, 4001, 10, 20]
        texts = [f"{i} ".ljust(n, "x") for i, n in enumerate(lengths)]
        seen = []

        def handler(path, body, authorization):
            queries = json.loads(body)["queries"]
            seen.append([int(q.split(" ", 1)[0]) for q in queries])
            return 200, _gliclass_answer(
                predictions=[
                    {"video": int(q.split(" ", 1)[0]) / 100, "image": 0.5}
                    for q in queries
                ]
            )

        server, url = _serve_sidecar(handler)
        try:
            scores = RemoteGliclassClient(url, GLICLASS_MODEL).classify(
                texts, "Which collection?", ROUTER_LABELS
            )
        finally:
            server.shutdown()

        assert seen == [[0, 1], [2], [3], [4, 5]]
        assert scores == [{"video": i / 100, "image": 0.5} for i in range(6)]

    def test_a_long_list_goes_in_requests_of_sixteen_answered_in_order(self):
        import json

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        texts = [f"search: query {i}" for i in range(40)]
        seen = []

        def handler(path, body, authorization):
            queries = json.loads(body)["queries"]
            seen.append(queries)
            # Each text's video score carries its position, so order shows.
            return 200, _gliclass_answer(
                predictions=[
                    {"video": int(q.rsplit(" ", 1)[1]) / 100, "image": 0.5}
                    for q in queries
                ]
            )

        server, url = _serve_sidecar(handler)
        try:
            scores = RemoteGliclassClient(url, GLICLASS_MODEL).classify(
                texts, "Which collection?", ROUTER_LABELS
            )
        finally:
            server.shutdown()

        assert seen == [texts[0:16], texts[16:32], texts[32:40]]
        assert scores == [{"video": i / 100, "image": 0.5} for i in range(40)]

    def test_a_failed_chunk_raises_instead_of_returning_part_of_the_list(self):
        import json

        import requests

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        calls = []

        def handler(path, body, authorization):
            calls.append(len(json.loads(body)["queries"]))
            if len(calls) == 2:
                return 503, b'{"detail": "gliclass: restarting"}'
            return 200, _gliclass_answer(
                predictions=[{"video": 0.5, "image": 0.5}] * calls[-1]
            )

        server, url = _serve_sidecar(handler)
        try:
            with pytest.raises(requests.HTTPError) as caught:
                RemoteGliclassClient(url, GLICLASS_MODEL).classify(
                    [f"search: q{i}" for i in range(40)],
                    "Which collection?",
                    ROUTER_LABELS,
                )
        finally:
            server.shutdown()

        assert (calls, caught.value.response.status_code) == ([16, 16], 503)

    def test_an_adapter_is_named_in_the_request_and_echoed_in_the_answer(self):
        import json

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        seen = {}

        def handler(path, body, authorization):
            (question,) = json.loads(body)["questions"]
            seen["adapter"] = question["adapter"]
            return 200, _gliclass_answer(adapter_id="tenant-a-v3")

        server, url = _serve_sidecar(handler)
        try:
            scores = RemoteGliclassClient(url, GLICLASS_MODEL).classify(
                self.TEXTS,
                "Which collection?",
                ROUTER_LABELS,
                adapter=("tenant-a-v3", "s3://router-adapters/tenant-a/v3"),
            )
        finally:
            server.shutdown()

        assert seen["adapter"] == {
            "id": "tenant-a-v3",
            "uri": "s3://router-adapters/tenant-a/v3",
        }
        assert scores == GLICLASS_PREDICTIONS

    def test_an_unloadable_adapter_raises_the_named_error(self):
        import json

        from cogniverse_core.common.models.model_loaders import (
            GliclassAdapterUnavailable,
            RemoteGliclassClient,
        )

        def handler(path, body, authorization):
            return 424, json.dumps(
                {
                    "error": "adapter_unavailable",
                    "adapter_id": "tenant-a-v3",
                    "adapter_uri": "s3://router-adapters/tenant-a/v3",
                    "reason": "FileNotFoundError: no objects under s3://router-adapters/tenant-a/v3",
                }
            ).encode()

        server, url = _serve_sidecar(handler)
        try:
            with pytest.raises(GliclassAdapterUnavailable) as caught:
                RemoteGliclassClient(url, GLICLASS_MODEL).classify(
                    self.TEXTS,
                    "Which collection?",
                    ROUTER_LABELS,
                    adapter=("tenant-a-v3", "s3://router-adapters/tenant-a/v3"),
                )
        finally:
            server.shutdown()

        assert (
            caught.value.adapter_id,
            caught.value.adapter_uri,
            caught.value.reason,
        ) == (
            "tenant-a-v3",
            "s3://router-adapters/tenant-a/v3",
            "FileNotFoundError: no objects under s3://router-adapters/tenant-a/v3",
        )

    @pytest.mark.parametrize(
        "answer, message",
        [
            (
                lambda: _gliclass_answer(model="other/model"),
                "names model 'other/model', not 'knowledgator/gliclass-v4-edge'",
            ),
            (
                lambda: _gliclass_answer(adapter_id="tenant-b"),
                "answer 0 names adapter 'tenant-b', not None",
            ),
            (
                lambda: _gliclass_answers([(GLICLASS_PREDICTIONS, None)] * 2),
                "must hold one answer per question (1)",
            ),
            (
                lambda: _gliclass_answer(predictions=GLICLASS_PREDICTIONS[:1]),
                "answer 0 must hold one prediction per text (2)",
            ),
            (
                lambda: _gliclass_answer(
                    predictions=[{"image": 0.1, "video": 0.9}, GLICLASS_PREDICTIONS[1]]
                ),
                "answer 0 prediction 0 must have exactly the labels ['video', 'image']",
            ),
            (
                lambda: _gliclass_answer(
                    predictions=[{"video": True, "image": 0.1}, GLICLASS_PREDICTIONS[1]]
                ),
                "answer 0 prediction 0 label 'video' must be a number",
            ),
        ],
        ids=["model", "adapter", "answers", "count", "labels", "value"],
    )
    def test_an_answer_the_router_cannot_use_is_refused(self, answer, message):
        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        server, url = _serve_sidecar(lambda path, body, auth: (200, answer()))
        try:
            with pytest.raises(ValueError) as caught:
                RemoteGliclassClient(url, GLICLASS_MODEL).classify(
                    self.TEXTS, "Which collection?", ROUTER_LABELS
                )
        finally:
            server.shutdown()

        assert str(caught.value) == (
            f"Remote GLiClass response from {url}/classify {message}"
        )

    def test_a_service_that_is_down_raises_the_transport_error(self):
        import requests

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        client = RemoteGliclassClient("http://127.0.0.1:29071", GLICLASS_MODEL)

        with pytest.raises(requests.ConnectionError):
            client.classify(self.TEXTS, "Which collection?", ROUTER_LABELS)

    def test_concurrent_requests_each_get_their_own_scores(self):
        import json
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient

        def handler(path, body, authorization):
            index = int(json.loads(body)["queries"][0].removeprefix("search: q"))
            share = index / 10
            return 200, _gliclass_answer(
                predictions=[{"video": share, "image": 1 - share}]
            )

        server, url = _serve_sidecar(handler)
        client = RemoteGliclassClient(url, GLICLASS_MODEL)
        barrier = threading.Barrier(8)

        def classify(index):
            barrier.wait(timeout=5)
            return client.classify(
                [f"search: q{index}"], "Which collection?", ROUTER_LABELS
            )

        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                answers = list(pool.map(classify, range(8)))
        finally:
            server.shutdown()

        assert answers == [
            [{"video": index / 10, "image": 1 - index / 10}] for index in range(8)
        ]
