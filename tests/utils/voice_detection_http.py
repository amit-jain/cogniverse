"""Voice detection over real HTTP for tests of its client and of the
transcription callers.

``served`` runs an ASGI app (the sound-embedding server's own) on a free local
port. ``ScriptedVoiceDetector`` speaks that server's ``POST /detect/voice``
and ``GET /detect/voice/rule`` for tests that need a chunk heard at a chosen
level under a chosen rule: it reads each request with the server's own
decoder, so audio the server refuses is refused here with the same answer,
and builds its answers with the server's response models.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Iterator

import numpy as np
from cogniverse_cli.modal_inference.servers import clap as clap_server
from fastapi import HTTPException

# What the cluster's detector measured for a chunk of each level: voiced_s,
# clear_s and event_share of the recorded answers pinned in
# tests/ingestion/integration/test_voice_detection_remote.py.
MEASURES = {
    "none": (0.0, 0.0, 0.2594),
    "voice": (1.12, 1.088, 0.585),
    "speech": (3.168, 2.944, 0.5033),
}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextmanager
def served(app) -> Iterator[str]:
    """``app`` over real HTTP; yields its base URL once it accepts requests."""
    import uvicorn

    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError(f"the app did not start on port {port} within 30 s")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


FAILING_BODY = b'{"detail":"detector failing"}'
SCRIPTED_RULE = "5c0de7ec7ed0a11e"


class ScriptedVoiceDetector:
    """A real HTTP server answering each chunk with ``heard(samples)``: a
    level, or an HTTP status to fail that chunk with.

    ``requests`` lists every chunk it decoded as ``(PCM16 bytes,
    Authorization header)``. ``fail_status`` answers every chunk with that
    status instead, ``raw_answer`` with those bytes under a 200, and
    ``delay_s`` holds each answer back that long.

    Every answer carries ``rule``, which ``GET /detect/voice/rule`` names
    too; ``rule_requests`` lists the Authorization header of each such
    request, ``rule_fail_status`` answers them with that status,
    ``raw_rule_answer`` with those bytes under a 200 and ``rule_delay_s``
    holds each back that long. ``rule_after`` maps a number of decoded chunks
    to the rule held from then on.
    """

    def __init__(self, heard: Callable[[np.ndarray], str | int] | None = None) -> None:
        self.heard = heard or (lambda samples: "speech")
        self.requests: list[tuple[bytes, str | None]] = []
        self.fail_status: int | None = None
        self.raw_answer: bytes | None = None
        self.delay_s = 0.0
        self.rule = SCRIPTED_RULE
        self.rule_after: dict[int, str] = {}
        self.rule_requests: list[str | None] = []
        self.rule_fail_status: int | None = None
        self.rule_delay_s = 0.0
        self.raw_rule_answer: bytes | None = None
        self._lock = threading.Lock()
        detector = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _answer(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path != "/detect/voice/rule":
                    self._answer(404, b'{"detail":"Not Found"}')
                    return
                with detector._lock:
                    detector.rule_requests.append(self.headers.get("Authorization"))
                    rule = detector.rule
                time.sleep(detector.rule_delay_s)
                if detector.rule_fail_status is not None:
                    self._answer(detector.rule_fail_status, FAILING_BODY)
                    return
                if detector.raw_rule_answer is not None:
                    self._answer(200, detector.raw_rule_answer)
                    return
                answer = clap_server.VoiceRuleResponse(
                    rule=rule, limits={}, libraries={}, event_model_sha256={}
                )
                self._answer(200, answer.model_dump_json().encode())

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path != "/detect/voice":
                    self._answer(404, b'{"detail":"Not Found"}')
                    return
                try:
                    samples = clap_server._decode_voice_chunk(
                        json.loads(raw)["audio_b64"]
                    )
                except HTTPException as refused:
                    # The bytes FastAPI answers an HTTPException with.
                    self._answer(
                        refused.status_code,
                        json.dumps(
                            {"detail": refused.detail},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ).encode(),
                    )
                    return
                with detector._lock:
                    detector.requests.append(
                        (samples.tobytes(), self.headers.get("Authorization"))
                    )
                    detector.rule = detector.rule_after.get(
                        len(detector.requests), detector.rule
                    )
                    rule = detector.rule
                time.sleep(detector.delay_s)
                if detector.fail_status is not None:
                    self._answer(detector.fail_status, FAILING_BODY)
                    return
                if detector.raw_answer is not None:
                    self._answer(200, detector.raw_answer)
                    return
                level = detector.heard(samples)
                if isinstance(level, int):
                    self._answer(level, FAILING_BODY)
                else:
                    voiced_s, clear_s, event_share = MEASURES[level]
                    answer = clap_server.VoiceDetectResponse(
                        heard=level,
                        voiced_s=voiced_s,
                        clear_s=clear_s,
                        event_share=event_share,
                        rule=rule,
                    )
                    self._answer(200, answer.model_dump_json().encode())

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "ScriptedVoiceDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
