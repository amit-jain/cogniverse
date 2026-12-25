"""How ``python -m cogniverse_runtime.upload_videos`` follows its uploads.

The upload route and its queue run for real in
``tests/runtime/integration/test_web_ops_ingestion.py``; the transport here
answers what they answer when they are full, down or slow.
"""

import threading

import httpx
import pytest

from cogniverse_runtime import upload_videos

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr(upload_videos, "POLL_INTERVAL_S", 0.0)


def _videos(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    return root


def _run(handler, video_dir, *, profiles=(), max_workers=1, timeout_s=30.0):
    with httpx.Client(
        base_url="http://runtime", transport=httpx.MockTransport(handler)
    ) as client:
        return list(
            upload_videos.upload_all(
                client, video_dir, "acme:prod", list(profiles), max_workers, timeout_s
            )
        )


def _queued(state="queued", profile="chunks", **more):
    return httpx.Response(
        200, json={"ingest_id": "i1", "state": state, "profile": profile, **more}
    )


def _state(state, **latest):
    return httpx.Response(200, json={"state": state, "latest": latest})


def _script(answers, seen):
    remaining = list(answers)

    def handler(request):
        seen.append(f"{request.method} {request.url.path}")
        answer = remaining.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return handler


def test_a_full_queue_is_waited_out_with_the_whole_file_sent_again(tmp_path):
    bodies = []

    def handler(request):
        bodies.append(request.read())
        if len(bodies) < 3:
            return httpx.Response(429, json={"detail": "queue full"})
        return _queued(state="complete")

    assert _run(handler, _videos(tmp_path, "a.mp4")) == [("a.mp4", ["chunks"], None)]
    assert [b"a.mp4\r\n" in body and b"acme:prod" in body for body in bodies] == [
        True,
        True,
        True,
    ]


def test_the_status_is_asked_again_while_the_runtime_is_unreachable(tmp_path):
    seen = []
    handler = _script(
        [
            _queued(),
            httpx.ConnectError("refused"),
            httpx.Response(503, json={"detail": "redis down"}),
            _state("running"),
            _state("complete"),
        ],
        seen,
    )

    assert _run(handler, _videos(tmp_path, "a.mp4")) == [("a.mp4", ["chunks"], None)]
    assert seen == ["POST /ingestion/upload"] + ["GET /ingestion/i1/status"] * 4


@pytest.mark.parametrize(
    ("answers", "error"),
    [
        (
            [_queued(), _state("failed", error="no frames")],
            "UploadFailed: chunks: ingest i1 is failed: no frames",
        ),
        (
            [_queued(), _state("partial", error="2 of 9 segments")],
            "UploadFailed: chunks: ingest i1 is partial: 2 of 9 segments",
        ),
        (
            [httpx.Response(503, text="no redis")],
            "UploadFailed: HTTP 503: no redis",
        ),
        ([httpx.ConnectError("refused")], "ConnectError: refused"),
        (
            [_queued(), httpx.Response(404, text="unknown ingest")],
            "UploadFailed: HTTP 404: unknown ingest",
        ),
    ],
    ids=["failed", "partial", "upload-refused", "runtime-down", "status-lost"],
)
def test_an_upload_that_did_not_complete_says_why(tmp_path, answers, error):
    assert _run(_script(answers, []), _videos(tmp_path, "a.mp4")) == [
        ("a.mp4", [], error)
    ]


@pytest.mark.parametrize(
    ("answers", "error"),
    [
        (
            [_queued(state="running")],
            "UploadFailed: chunks: ingest i1 is still running",
        ),
        (
            [httpx.Response(429, text="queue full")],
            "UploadFailed: HTTP 429: queue full",
        ),
    ],
    ids=["ingest", "queue"],
)
def test_waiting_ends_at_the_timeout(tmp_path, answers, error):
    assert _run(_script(answers, []), _videos(tmp_path, "a.mp4"), timeout_s=0.0) == [
        ("a.mp4", [], error)
    ]


def test_every_default_profile_of_an_upload_is_followed(tmp_path):
    beside = [{"ingest_id": "i2", "state": "queued", "profile": "frames"}]
    states = {"i1": _state("complete"), "i2": _state("failed", error="no model")}

    def handler(request):
        if request.method == "POST":
            assert b'name="profile"' not in request.read()
            return _queued(beside=beside)
        return states[request.url.path.split("/")[2]]

    assert _run(handler, _videos(tmp_path, "a.mp4")) == [
        ("a.mp4", [], "UploadFailed: frames: ingest i2 is failed: no model")
    ]


def test_at_most_max_workers_uploads_run_at_once_and_one_failure_stops_none(tmp_path):
    lock, together = threading.Lock(), threading.Barrier(3)
    running, peak = 0, 0

    def handler(request):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        together.wait(timeout=30)
        with lock:
            running -= 1
        if b"v2.mp4" in request.read():
            return httpx.Response(400, text="unreadable")
        return _queued(state="complete")

    names = [f"v{i}.mp4" for i in range(6)]
    results = _run(handler, _videos(tmp_path, *names), max_workers=3)

    assert peak == 3
    assert results == [
        (name, [], "UploadFailed: HTTP 400: unreadable")
        if name == "v2.mp4"
        else (name, ["chunks"], None)
        for name in names
    ]


def test_only_videos_are_found_in_every_directory_in_order(tmp_path):
    _videos(tmp_path, "z.mp4", "b/c.MOV", "b/notes.txt", "a.mkv", "photo.jpg")

    assert [
        path.relative_to(tmp_path).as_posix()
        for path in upload_videos.find_videos(tmp_path)
    ] == ["a.mkv", "b/c.MOV", "z.mp4"]


@pytest.mark.parametrize(
    ("make", "reason"),
    [(True, "holds no video"), (False, "is not a directory")],
    ids=["empty", "missing"],
)
def test_nothing_to_upload_fails_the_command(tmp_path, capsys, make, reason):
    target = tmp_path / "videos"
    if make:
        target.mkdir()

    code = upload_videos.main(
        ["--video-dir", str(target), "--tenant-id", "a", "--runtime-url", "http://x"]
    )

    captured = capsys.readouterr()
    assert (code, captured.out, captured.err) == (
        1,
        "",
        f"Upload failed: {target} {reason}\n",
    )
