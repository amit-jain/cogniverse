"""Upload every video in a directory through a running runtime.

The video-ingestion WorkflowTemplate runs this inside the runtime image:
``python -m cogniverse_runtime.upload_videos``. Each video goes to
``/ingestion/upload`` once per profile and is followed until its ingest ends,
so the command fails when any video was not ingested in full.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

import httpx

from cogniverse_runtime.ingestion.strategies import UPLOAD_TYPE_EXTENSIONS
from cogniverse_runtime.ingestion_worker.queue import TERMINAL_STATUS_STATES

POLL_INTERVAL_S = 2.0
# An upload answers once the file is stored and queued.
REQUEST_TIMEOUT = httpx.Timeout(300.0, connect=10.0)


class UploadFailed(RuntimeError):
    """A video that was not ingested in full; the message names the reason."""


def find_videos(video_dir: Path) -> List[Path]:
    """The videos under ``video_dir``, sorted."""
    if not video_dir.is_dir():
        raise UploadFailed(f"{video_dir} is not a directory")
    videos = sorted(
        path
        for path in video_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in UPLOAD_TYPE_EXTENSIONS["video"]
    )
    if not videos:
        raise UploadFailed(f"{video_dir} holds no video")
    return videos


def _answer(response: httpx.Response) -> dict[str, Any]:
    if response.status_code not in (200, 202):
        raise UploadFailed(f"HTTP {response.status_code}: {response.text[:300]}")
    return response.json()


def _upload(
    client: httpx.Client, video: Path, name: str, form: dict[str, str], deadline: float
) -> dict[str, Any]:
    """Post ``video``, waiting while the ingest queue is full (429)."""
    while True:
        with video.open("rb") as content:
            response = client.post(
                "/ingestion/upload", files={"file": (name, content)}, data=form
            )
        if response.status_code != 429 or time.monotonic() >= deadline:
            return _answer(response)
        time.sleep(POLL_INTERVAL_S)


def _status(client: httpx.Client, ingest_id: str, deadline: float) -> dict[str, Any]:
    """The ingest's status, asking again while the runtime or its status store
    is unreachable: the ingest runs on without them."""
    while True:
        try:
            response = client.get(f"/ingestion/{ingest_id}/status")
        except httpx.TransportError:
            if time.monotonic() >= deadline:
                raise
        else:
            if response.status_code != 503 or time.monotonic() >= deadline:
                return _answer(response)
        time.sleep(POLL_INTERVAL_S)


def _wait_for_ingest(
    client: httpx.Client, ingest: dict[str, Any], deadline: float
) -> None:
    """Follow one ingest to its end; raise unless it completed."""
    state = ingest["state"]
    latest: dict[str, Any] = {}
    while state not in TERMINAL_STATUS_STATES:
        if time.monotonic() >= deadline:
            raise UploadFailed(
                f"{ingest['profile']}: ingest {ingest['ingest_id']} is still {state}"
            )
        time.sleep(POLL_INTERVAL_S)
        status = _status(client, ingest["ingest_id"], deadline)
        state, latest = status["state"], status.get("latest") or {}
    if state != "complete":
        raise UploadFailed(
            f"{ingest['profile']}: ingest {ingest['ingest_id']} is {state}: "
            f"{latest.get('error') or ingest.get('error')}"
        )


def upload_video(
    client: httpx.Client,
    video: Path,
    name: str,
    tenant_id: str,
    profile: Optional[str],
    timeout_s: float,
) -> List[str]:
    """Ingest ``video`` under ``profile``, or under the tenant's default video
    profiles when None. Returns the profiles it was ingested under."""
    deadline = time.monotonic() + timeout_s
    form = {"tenant_id": tenant_id, **({"profile": profile} if profile else {})}
    body = _upload(client, video, name, form, deadline)
    ingests = [body, *body.get("beside", [])]
    for ingest in ingests:
        _wait_for_ingest(client, ingest, deadline)
    return [ingest["profile"] for ingest in ingests]


def upload_all(
    client: httpx.Client,
    video_dir: Path,
    tenant_id: str,
    profiles: List[str],
    max_workers: int,
    timeout_s: float,
) -> Iterator[Tuple[str, List[str], Optional[str]]]:
    """Upload every video under every profile, ``max_workers`` at a time.

    Yields each upload's file name, the profiles it was ingested under and,
    when it failed, why. One failure does not stop the others.
    """
    videos = find_videos(video_dir)

    def run(job: Tuple[Path, Optional[str]]):
        video, profile = job
        name = video.relative_to(video_dir).as_posix()
        try:
            done = upload_video(client, video, name, tenant_id, profile, timeout_s)
        except (UploadFailed, httpx.HTTPError, OSError) as exc:
            return name, [profile] if profile else [], f"{type(exc).__name__}: {exc}"
        return name, done, None

    jobs = [(video, profile) for video in videos for profile in (profiles or [None])]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        yield from pool.map(run, jobs)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--runtime-url", required=True)
    parser.add_argument(
        "--profiles",
        default="",
        help="comma-separated; empty uses the tenant's default video profiles",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=3600.0,
        help="how long one video's ingest may take, queueing included",
    )
    args = parser.parse_args(argv)

    profiles = [name.strip() for name in args.profiles.split(",") if name.strip()]
    failed = total = 0
    try:
        with httpx.Client(base_url=args.runtime_url, timeout=REQUEST_TIMEOUT) as client:
            for name, done, error in upload_all(
                client,
                args.video_dir,
                args.tenant_id,
                profiles,
                args.max_workers,
                args.timeout_seconds,
            ):
                total += 1
                failed += error is not None
                under = ", ".join(done) or "default profiles"
                print(f"{'FAILED' if error else 'ok'} {name} ({under})", end="")
                print(f": {error}" if error else "", flush=True)
    except UploadFailed as exc:
        print(f"Upload failed: {exc}", file=sys.stderr)
        return 1
    print(f"{total - failed} of {total} uploads ingested")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
