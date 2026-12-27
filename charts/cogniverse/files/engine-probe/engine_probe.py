"""Liveness and readiness checks for a vLLM model server, run in its container.

The API process answers /health 200 while the engine process is stuck in a
step. ``liveness`` reads the counters the engine feeds and the API process's
count of requests in flight. Once work has arrived and no counter has moved
for ``--stall-seconds``, it sends one small request of its own; the check
fails when that request gets no answer. ``readiness`` sends nothing and
writes nothing: it fails while /health does not answer or while the last
liveness check request went unanswered.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import http.client
import io
import json
import os
import sys
import time
import urllib.request
import uuid
import wave

PROGRESS_SERIES = (
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_success_total",
    "vllm:iteration_tokens_total_count",
)
RUNNING_SERIES = "vllm:num_requests_running"
WAITING_SERIES = "vllm:num_requests_waiting"
START_SERIES = "process_start_time_seconds"
REQUIRED_SERIES = (*PROGRESS_SERIES, RUNNING_SERIES, WAITING_SERIES, START_SERIES)

READ_TIMEOUT_SECONDS = 5.0
CHECK_PATHS = {
    "completion": "/v1/completions",
    "pooling": "/pooling",
    "transcription": "/v1/audio/transcriptions",
}


class ProbeFailure(Exception):
    pass


def _reason(error: Exception) -> str:
    status = getattr(error, "code", None)
    if isinstance(status, int):
        return f"HTTP {status}"
    return str(getattr(error, "reason", error)) or type(error).__name__


def _fetch(request: str | urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _read(url: str, timeout: float) -> bytes:
    try:
        return _fetch(url, timeout)
    except (OSError, http.client.HTTPException) as error:
        raise ProbeFailure(f"cannot read {url}: {_reason(error)}") from error


def read_engine(base: str, timeout: float) -> dict[str, float]:
    url = f"{base}/metrics"
    totals: dict[str, float] = {}
    for line in _read(url, timeout).decode().splitlines():
        if not line or line.startswith("#"):
            continue
        series, _, value = line.rpartition(" ")
        name = series.split("{", 1)[0]
        if name not in REQUIRED_SERIES:
            continue
        try:
            totals[name] = totals.get(name, 0.0) + float(value)
        except ValueError as error:
            raise ProbeFailure(
                f"{url} has an unreadable line: {line[:200]!r}"
            ) from error
    missing = [name for name in REQUIRED_SERIES if name not in totals]
    if missing:
        raise ProbeFailure(f"{url} has no {', '.join(missing)}")
    return totals


def read_in_flight(base: str, timeout: float) -> int:
    url = f"{base}/load"
    body = _read(url, timeout)
    try:
        return int(json.loads(body)["server_load"])
    except (ValueError, KeyError, TypeError) as error:
        raise ProbeFailure(f"{url} answered {body[:200]!r}") from error


def _silence() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)
    return buffer.getvalue()


def _check_request(base: str, kind: str, model: str) -> urllib.request.Request:
    url = f"{base}{CHECK_PATHS[kind]}"
    if kind == "transcription":
        boundary = uuid.uuid4().hex
        body = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n'
            f"{model}\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; "
            'name="file"; filename="check.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode()
        body += _silence() + f"\r\n--{boundary}--\r\n".encode()
        content_type = f"multipart/form-data; boundary={boundary}"
    else:
        payload = (
            {"model": model, "prompt": "ok", "max_tokens": 1}
            if kind == "completion"
            else {"model": model, "input": "ok"}
        )
        body = json.dumps(payload).encode()
        content_type = "application/json"
    return urllib.request.Request(
        url, data=body, headers={"Content-Type": content_type}
    )


def check_engine(base: str, kind: str, timeout: float, read_timeout: float) -> None:
    """Ask the engine for one small result; raise when none comes back."""
    models_url = f"{base}/v1/models"
    listing = _read(models_url, read_timeout)
    try:
        model = json.loads(listing)["data"][0]["id"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ProbeFailure(f"{models_url} answered {listing[:200]!r}") from error
    request = _check_request(base, kind, model)
    try:
        _fetch(request, timeout)
    except (OSError, http.client.HTTPException) as error:
        raise ProbeFailure(
            f"a check request to {CHECK_PATHS[kind]} got no answer: {_reason(error)}"
        ) from error


@contextlib.contextmanager
def _locked(state_file: str):
    with open(f"{state_file}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _load(state_file: str) -> dict | None:
    try:
        with open(state_file) as handle:
            raw = handle.read()
    except FileNotFoundError:
        return None
    try:
        state = json.loads(raw)
        return {
            "started": float(state["started"]),
            "progress": float(state["progress"]),
            "stalled_since": (
                None
                if state["stalled_since"] is None
                else float(state["stalled_since"])
            ),
            "check_failed": state["check_failed"] is True,
        }
    except (ValueError, KeyError, TypeError) as error:
        raise ProbeFailure(
            f"state file {state_file} is unreadable: {raw[:200]!r}"
        ) from error


def _save(state_file: str, state: dict) -> None:
    scratch = f"{state_file}.tmp"
    with open(scratch, "w") as handle:
        json.dump(state, handle)
    os.replace(scratch, state_file)


def record(
    state_file: str, started: float, progress: float, working: bool, now: float
) -> float | None:
    """Fold one reading into the kept state; return when the stall began.

    The stall clock starts at a reading that shows work and stops only when
    a counter moves, so a client that gives up on a stuck engine does not
    reset it.
    """
    fresh = {
        "started": started,
        "progress": progress,
        "stalled_since": None,
        "check_failed": False,
    }
    with _locked(state_file):
        state = _load(state_file)
        if state is None or state["started"] != started:
            state = fresh
        elif progress > state["progress"]:
            state = fresh
        elif progress < state["progress"]:
            # A run that overlapped this one already kept a later reading.
            return None
        if state["stalled_since"] is None and working:
            state["stalled_since"] = now
        _save(state_file, state)
        return state["stalled_since"]


def record_check(
    state_file: str, started: float, stalled_since: float, answered: bool
) -> None:
    """Keep the outcome of a check request, unless progress came meanwhile."""
    with _locked(state_file):
        state = _load(state_file)
        if (
            state is None
            or state["started"] != started
            or state["stalled_since"] != stalled_since
        ):
            return
        if answered:
            state["stalled_since"] = None
        state["check_failed"] = not answered
        _save(state_file, state)


def liveness(args: argparse.Namespace) -> str:
    # 503 once the API process has seen its engine process die.
    _read(f"{args.url}/health", args.read_timeout_seconds)
    totals = read_engine(args.url, args.read_timeout_seconds)
    in_flight = read_in_flight(args.url, args.read_timeout_seconds)
    running = int(totals[RUNNING_SERIES])
    waiting = int(totals[WAITING_SERIES])
    started = totals[START_SERIES]
    progress = sum(totals[name] for name in PROGRESS_SERIES)
    working = in_flight > 0 or running > 0 or waiting > 0
    now = time.monotonic()

    stalled_since = record(args.state_file, started, progress, working, now)
    if stalled_since is None:
        return "engine working" if working else "engine idle"
    if stalled_since == now:
        return "engine working"
    stalled_for = int(now - stalled_since)
    if stalled_for < args.stall_seconds:
        return (
            f"work seen, no progress counter has moved for {stalled_for}s; "
            f"the engine is checked at {args.stall_seconds}s"
        )
    try:
        check_engine(
            args.url, args.check, args.check_timeout_seconds, args.read_timeout_seconds
        )
    except ProbeFailure as failure:
        record_check(args.state_file, started, stalled_since, answered=False)
        raise ProbeFailure(
            f"engine stuck: work seen, no progress counter has moved for "
            f"{stalled_for}s (in flight {in_flight}, running {running}, "
            f"waiting {waiting}); {failure}"
        ) from failure
    record_check(args.state_file, started, stalled_since, answered=True)
    return f"engine answered a check request after {stalled_for}s without progress"


def readiness(args: argparse.Namespace) -> str:
    _read(f"{args.url}/health", args.read_timeout_seconds)
    state = _load(args.state_file)
    if state is not None and state["check_failed"]:
        raise ProbeFailure(
            "engine stuck: the last liveness check request got no answer"
        )
    return "ready"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    probes = parser.add_subparsers(dest="probe", required=True)
    live = probes.add_parser("liveness")
    live.add_argument("--check", required=True, choices=sorted(CHECK_PATHS))
    live.add_argument("--stall-seconds", required=True, type=int)
    live.add_argument("--check-timeout-seconds", required=True, type=float)
    live.set_defaults(run=liveness)
    probes.add_parser("readiness").set_defaults(run=readiness)
    for probe in (live, probes.choices["readiness"]):
        probe.add_argument(
            "--read-timeout-seconds", type=float, default=READ_TIMEOUT_SECONDS
        )
        probe.add_argument("--url", default="http://127.0.0.1:8000")
        probe.add_argument("--state-file", default="/tmp/engine-probe.json")
    args = parser.parse_args(argv)
    try:
        print(args.run(args))
    except ProbeFailure as failure:
        print(failure)
        return 1
    except OSError as error:
        print(f"cannot keep state in {args.state_file}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
