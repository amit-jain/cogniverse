"""The served runtime writes its log records from writer threads.

Each test owns its loggers and the streams behind them: a string buffer, or a
real one-page OS pipe that nothing reads, which makes every write to it wait as
a container's output pipe does while its reader is behind.
"""

from __future__ import annotations

import asyncio
import fcntl
import io
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Iterator

import pytest

from cogniverse_runtime.runtime_cli import log_writes_off_the_loop

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]

THREADS = 8
RECORDS_PER_THREAD = 50
HOLD_S = 2.0
"""How long the pipe stays full before anything reads it."""


@contextmanager
def _logger(handler: logging.Handler) -> Iterator[logging.Logger]:
    logger = logging.getLogger(f"test_log_writes.{uuid.uuid4().hex}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield logger
    finally:
        logger.removeHandler(handler)


@contextmanager
def _full_pipe() -> Iterator[tuple[int, int]]:
    """``(read_fd, write_fd)`` of a one-page pipe filled to capacity."""
    read_fd, write_fd = os.pipe()
    fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, os.sysconf("SC_PAGE_SIZE"))
    filler = os.open(f"/proc/self/fd/{write_fd}", os.O_WRONLY | os.O_NONBLOCK)
    try:
        while True:
            os.write(filler, b"\n")
    except BlockingIOError:
        pass
    finally:
        os.close(filler)
    try:
        yield read_fd, write_fd
    finally:
        os.close(read_fd)


class _LateReader(threading.Thread):
    """Reads the pipe to its end, starting ``HOLD_S`` after it is started."""

    def __init__(self, read_fd: int) -> None:
        super().__init__()
        self._read_fd = read_fd
        self.read = bytearray()
        self.started_at = 0.0

    def run(self) -> None:
        time.sleep(HOLD_S)
        self.started_at = time.monotonic()
        while chunk := os.read(self._read_fd, 1 << 16):
            self.read.extend(chunk)

    def lines(self) -> list[str]:
        return [line for line in self.read.decode().splitlines() if line]


def _log_writers() -> list[str]:
    return [
        thread.name for thread in threading.enumerate() if thread.name == "log-writer"
    ]


def test_records_reach_each_stream_as_formatted_when_logged_in_logging_order():
    stream = io.StringIO()
    named = logging.StreamHandler(stream)
    named.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    bare = logging.StreamHandler(stream)
    bare.setFormatter(logging.Formatter("B %(message)s"))
    shown = ["first"]
    with _logger(named) as a, _logger(bare) as b:
        with log_writes_off_the_loop():
            shared = (named.stream is bare.stream, named.stream is stream)
            a.info("listed %s", shown)
            shown.append("second")
            b.warning("plain")
            a.error("third")
        restored = (named.stream is stream, bare.stream is stream)

    assert shared == (True, False)
    assert stream.getvalue() == "INFO listed ['first']\nB plain\nERROR third\n"
    assert restored == (True, True)
    assert _log_writers() == []


def test_logging_threads_do_not_wait_for_a_stream_nobody_reads():
    """Concurrent loggers all return before anything reads the full pipe;
    every record is written, each thread's in order, once it drains."""
    with _full_pipe() as (read_fd, write_fd):
        stream = io.TextIOWrapper(
            io.FileIO(write_fd, "w", closefd=False), write_through=True
        )
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(message)s"))
        start = threading.Barrier(THREADS)

        def log_all(logger: logging.Logger, index: int) -> None:
            start.wait()
            for record in range(RECORDS_PER_THREAD):
                logger.info("t%d r%d", index, record)

        reader = _LateReader(read_fd)
        with _logger(handler) as logger:
            with log_writes_off_the_loop():
                reader.start()
                threads = [
                    threading.Thread(target=log_all, args=(logger, index))
                    for index in range(THREADS)
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                logged_at = time.monotonic()
        os.close(write_fd)
        reader.join()

    assert logged_at < reader.started_at, (logged_at, reader.started_at)
    lines = reader.lines()
    assert sorted(lines) == sorted(
        f"t{index} r{record}"
        for index in range(THREADS)
        for record in range(RECORDS_PER_THREAD)
    )
    for index in range(THREADS):
        assert [line for line in lines if line.startswith(f"t{index} ")] == [
            f"t{index} r{record}" for record in range(RECORDS_PER_THREAD)
        ]


def test_an_event_loop_logging_into_a_full_pipe_keeps_running():
    """A coroutine logging on every step, as the serving loop does per
    request, runs to its end before anything reads the full pipe."""
    with _full_pipe() as (read_fd, write_fd):
        stream = io.TextIOWrapper(
            io.FileIO(write_fd, "w", closefd=False), write_through=True
        )
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(message)s"))

        async def serve(logger: logging.Logger) -> float:
            for request in range(RECORDS_PER_THREAD):
                logger.info("request %d", request)
                await asyncio.sleep(0)
            return time.monotonic()

        reader = _LateReader(read_fd)
        with _logger(handler) as logger:
            with log_writes_off_the_loop():
                reader.start()
                served_at = asyncio.run(serve(logger))
        os.close(write_fd)
        reader.join()

    assert served_at < reader.started_at, (served_at, reader.started_at)
    assert reader.lines() == [
        f"request {request}" for request in range(RECORDS_PER_THREAD)
    ]


def test_a_stream_that_refuses_a_write_is_reported_and_later_records_still_go(
    capsys,
):
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    stream = io.TextIOWrapper(io.FileIO(write_fd, "w"), write_through=True)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    with _logger(handler) as logger:
        with log_writes_off_the_loop():
            logger.error("lost")
            logger.error("also lost")
    stream.close()

    reported = capsys.readouterr().err.splitlines()
    assert reported.count("--- Logging error ---") == 2
    assert [line for line in reported if line.startswith("BrokenPipeError")] == [
        "BrokenPipeError: [Errno 32] Broken pipe",
        "BrokenPipeError: [Errno 32] Broken pipe",
    ]
    assert [line for line in reported if line.startswith("Text not written")] == [
        "Text not written: 'lost\\n'",
        "Text not written: 'also lost\\n'",
    ]
    assert _log_writers() == []


def test_a_handler_without_a_stream_yet_keeps_none(tmp_path):
    handler = logging.FileHandler(tmp_path / "later.log", delay=True)
    with _logger(handler) as logger:
        with log_writes_off_the_loop():
            during = handler.stream
        logger.warning("opened now")
    handler.close()

    assert during is None
    assert (tmp_path / "later.log").read_text() == "opened now\n"


_SERVER = """
import logging
import sys

import uvicorn

from cogniverse_runtime.runtime_cli import _run_server

logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")


async def app(scope, receive, send):
    while True:
        message = await receive()
        if message["type"] == "lifespan.startup":
            await send({"type": "lifespan.startup.complete"})
        elif message["type"] == "lifespan.shutdown":
            logging.getLogger("app").info("shut down")
            await send({"type": "lifespan.shutdown.complete"})
            return


_run_server(uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=int(sys.argv[1]))))
"""


def test_a_sigterm_while_the_output_waits_ends_the_server_after_its_last_records():
    """Uvicorn raises the SIGTERM it shut down on again; the process writes
    out the records its shutdown queued before the signal ends it."""
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    read_fd, write_fd = os.pipe()
    fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, os.sysconf("SC_PAGE_SIZE"))
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVER, str(port)],
        stdout=write_fd,
        stderr=write_fd,
        env=dict(os.environ, PYTHONUNBUFFERED="1"),
    )
    try:
        startup = bytearray()
        deadline = time.monotonic() + 60
        while b"(Press CTRL+C to quit)\n" not in startup:
            assert time.monotonic() < deadline, startup.decode()
            startup.extend(os.read(read_fd, 1 << 16))
        filler = os.open(f"/proc/self/fd/{write_fd}", os.O_WRONLY | os.O_NONBLOCK)
        try:
            while True:
                os.write(filler, b"\n")
        except BlockingIOError:
            pass
        finally:
            os.close(filler)
        server.send_signal(signal.SIGTERM)
        time.sleep(HOLD_S)
        waiting = server.poll()
        os.close(write_fd)
        reader = _LateReader(read_fd)
        reader.start()
        code = server.wait(timeout=60)
        reader.join()
    finally:
        if server.poll() is None:
            server.kill()
        os.close(read_fd)

    assert waiting is None
    assert code == -signal.SIGTERM
    assert reader.lines() == [
        "INFO:     Shutting down",
        "INFO:     Waiting for application shutdown.",
        "app shut down",
        "INFO:     Application shutdown complete.",
        f"INFO:     Finished server process [{server.pid}]",
    ]
