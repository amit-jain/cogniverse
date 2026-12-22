"""Wait for the backend, then serve the runtime from its uvicorn workers."""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import queue
import signal
import socket
import sys
import threading
import traceback
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Optional, TextIO
from urllib.parse import urlparse

from uvicorn.supervisors.multiprocess import Multiprocess

from cogniverse_runtime.startup_wait import (
    DependencyWaitAborted,
    wait_for_startup_dependency,
)

if TYPE_CHECKING:
    import uvicorn

logger = logging.getLogger("cogniverse_runtime.runtime_cli")

APP = "cogniverse_runtime.main:app"


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    stop = threading.Event()
    previous_sigterm = signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        from cogniverse_foundation.config.bootstrap import BootstrapConfig
        from cogniverse_foundation.config.unified_config import SystemConfig
        from cogniverse_runtime.backend_startup import (
            BACKEND_STARTUP_RETRY_INTERVAL_S,
            BACKEND_STARTUP_WAIT_BUDGET_S,
            BackendStartupState,
            _bootstrap_metadata_schemas,
            _wait_for_backend_startup,
        )
        from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError
        from cogniverse_vespa.config_utils import calculate_config_port

        bootstrap = BootstrapConfig.from_environment()
        vespa_base = f"{bootstrap.backend_url}:{bootstrap.backend_port}"
        host = urlparse(bootstrap.backend_url).hostname or bootstrap.backend_url
        config_server_base = (
            f"http://{host}:{calculate_config_port(bootstrap.backend_port)}"
        )
        metadata_deployed = False

        def ready() -> None:
            nonlocal metadata_deployed
            state = asyncio.run(
                _wait_for_backend_startup(vespa_base, config_server_base, budget_s=0)
            )
            if state is BackendStartupState.FEED_READY:
                return
            if state is BackendStartupState.FRESH_INSTALL and not metadata_deployed:
                logger.info("Fresh backend detected; deploying metadata schemas")
                _bootstrap_metadata_schemas(bootstrap, SystemConfig().application_name)
                metadata_deployed = True
            raise ConfigStoreUnavailableError(
                f"Backend data and config planes did not become ready at {vespa_base}"
            )

        logger.info("Waiting for backend startup readiness at %s...", vespa_base)
        wait_for_startup_dependency(
            ready,
            dependency="Backend startup dependency",
            process="runtime",
            timeout_seconds=float(
                os.environ.get(
                    "RUNTIME_STARTUP_GRACE_SECONDS", BACKEND_STARTUP_WAIT_BUDGET_S
                )
            ),
            poll_interval_seconds=BACKEND_STARTUP_RETRY_INTERVAL_S,
            retry_forever=True,
            abort=stop.is_set,
            log=logger,
        )
        if stop.is_set():
            return 0
        logger.info("Backend feed endpoint is ready")
    except DependencyWaitAborted as aborted:
        logger.info("Runtime stopping before startup: %s", aborted)
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)

    return serve(sys.argv[1:])


def serve(args: Sequence[str]) -> int:
    """Serve the runtime with uvicorn's command-line arguments and UVICORN_* env.

    ``--reload`` runs uvicorn as its own command line does. One worker serves
    from this process; more workers run under ``RuntimeWorkerSupervisor``.
    """
    import uvicorn
    from uvicorn.main import STARTUP_FAILURE

    config = uvicorn_config(args)
    if config.should_reload:
        uvicorn.main(args=[APP, *args])
        return 0
    if config.workers == 1:
        server = uvicorn.Server(config)
        try:
            _run_server(server)
        except KeyboardInterrupt:
            pass
        finally:
            if config.uds and os.path.exists(config.uds):
                os.remove(config.uds)
        return 0 if server.started else STARTUP_FAILURE
    supervisor = RuntimeWorkerSupervisor(config)
    supervisor.run()
    return supervisor.exit_code


def _run_server(
    server: uvicorn.Server, sockets: Optional[list[socket.socket]] = None
) -> None:
    """Serve with the app loaded first, so every logger it writes through
    exists, and every log write made from a writer thread.

    Uvicorn raises a SIGTERM again once it has shut down; the process then
    writes out every queued record before the signal ends it.
    """
    server.config.load()
    with log_writes_off_the_loop() as write_out:
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(
            signal.SIGTERM, functools.partial(_end_after, write_out, previous)
        )
        try:
            server.run(sockets=sockets)
        finally:
            signal.signal(signal.SIGTERM, previous)


def _end_after(write_out: Callable[[], None], previous, signum: int, _frame) -> None:
    """Write out the queued log records, then hand ``signum`` to ``previous``."""
    write_out()
    signal.signal(signum, previous)
    signal.raise_signal(signum)


class _StreamWriter:
    """Writes the text log handlers emit to ``stream`` from a thread of its own."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self._pending: queue.SimpleQueue[Optional[str]] = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._write, name="log-writer", daemon=True
        )
        self._thread.start()

    def write(self, text: str) -> int:
        self._pending.put(text)
        return len(text)

    def flush(self) -> None:
        """The writer thread flushes the stream after every write."""

    def close(self) -> None:
        """Return once everything written so far is on the stream."""
        self._pending.put(None)
        self._thread.join()

    def _write(self) -> None:
        while (text := self._pending.get()) is not None:
            try:
                self.stream.write(text)
                self.stream.flush()
            except Exception:
                # What logging does with a record its stream refused: report it
                # on stderr and keep serving the records after it.
                try:
                    sys.stderr.write(
                        f"--- Logging error ---\n{traceback.format_exc()}"
                        f"Text not written: {text!r}\n"
                    )
                except OSError:
                    pass


@contextmanager
def log_writes_off_the_loop() -> Iterator[Callable[[], None]]:
    """Every stream handler of every configured logger writes from a thread.

    A record is still formatted by the thread that logs it; the write to the
    stream moves to one writer thread per stream. A write to the container's
    output pipe waits whenever the pipe's reader falls behind, and the serving
    loop logs on every request, so written from the loop it would stop serving
    for as long.

    Yields ``write_out``, which gives every handler its stream back once each
    record handed to a writer is written; leaving the block calls it too.
    """
    loggers = [
        logging.getLogger(),
        *(
            candidate
            for candidate in logging.Logger.manager.loggerDict.values()
            if isinstance(candidate, logging.Logger)
        ),
    ]
    writers: dict[int, _StreamWriter] = {}
    moved: list[tuple[logging.StreamHandler, TextIO]] = []

    def write_out() -> None:
        while moved:
            handler, stream = moved.pop()
            handler.setStream(stream)
        while writers:
            writers.popitem()[1].close()

    try:
        for each in loggers:
            for handler in each.handlers:
                # A handler whose stream is a read-only property (logging's
                # last-resort handler class) looks up sys.stderr per record.
                if not isinstance(handler, logging.StreamHandler) or isinstance(
                    getattr(type(handler), "stream", None), property
                ):
                    continue
                stream = handler.stream
                if stream is None or isinstance(stream, _StreamWriter):
                    continue
                if id(stream) not in writers:
                    writers[id(stream)] = _StreamWriter(stream)
                handler.setStream(writers[id(stream)])
                moved.append((handler, stream))
        yield write_out
    finally:
        write_out()


def uvicorn_config(args: Sequence[str]) -> uvicorn.Config:
    """The Config uvicorn's command line builds for the runtime app."""
    import uvicorn
    from uvicorn.config import LOGGING_CONFIG
    from uvicorn.main import main as uvicorn_cli

    params = uvicorn_cli.make_context(uvicorn_cli.name, [APP, *args]).params
    sys.path.insert(0, params.pop("app_dir"))
    if params["log_config"] is None:
        params["log_config"] = LOGGING_CONFIG
    for key in ("reload_dirs", "reload_includes", "reload_excludes"):
        params[key] = params[key] or None
    params["headers"] = [header.split(":", 1) for header in params["headers"]]
    return uvicorn.Config(**params)


class RuntimeWorkerSupervisor(Multiprocess):
    """uvicorn's worker supervisor, run as the runtime container's main process.

    Each worker opens its own ``SO_REUSEPORT`` listener once its lifespan has
    started, so the kernel spreads connections across workers and the port
    accepts only while a worker serves. SIGUSR1 (configuration hot-reload)
    reaches every worker. A worker that exits stops the runtime with status
    1, so the container restarts as it does when a single process exits.
    """

    def __init__(self, config: uvicorn.Config) -> None:
        if config.uds is not None or config.fd is not None:
            raise ValueError(
                "Runtime workers each listen on --host/--port; --uds and --fd "
                "serve one process"
            )
        super().__init__(
            config, target=functools.partial(_serve_worker, config), sockets=[]
        )
        self.exit_code = 0

    def run(self) -> None:
        logger.info(
            "Starting %d runtime worker processes on %s:%d",
            self.processes_num,
            self.config.host,
            self.config.port,
        )
        super().run()

    def handle_usr1(self) -> None:
        for process in self.processes:
            if process.process.exitcode is None:
                os.kill(process.pid, signal.SIGUSR1)

    def keep_subprocess_alive(self) -> None:
        if self.should_exit.is_set():
            return
        for process in self.processes:
            exit_code = process.process.exitcode
            if exit_code is not None:
                logger.error(
                    "Runtime worker %d exited with code %d; stopping the runtime",
                    process.pid,
                    exit_code,
                )
                self.exit_code = 1
                self.should_exit.set()
                return


def _serve_worker(config: uvicorn.Config, _inherited: list[socket.socket]) -> None:
    """Serve one worker on its own listener; uvicorn hands it no sockets."""
    import uvicorn
    from uvicorn.main import STARTUP_FAILURE

    # A reload request arriving before the lifespan installs its handler must
    # not terminate the worker; the lifespan reads configuration afresh.
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    family = socket.AF_INET6 if ":" in config.host else socket.AF_INET
    listener = socket.socket(family, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    listener.bind((config.host, config.port))
    server = uvicorn.Server(config)
    _run_server(server, sockets=[listener])
    if not server.started:
        sys.exit(STARTUP_FAILURE)


if __name__ == "__main__":
    raise SystemExit(main())
