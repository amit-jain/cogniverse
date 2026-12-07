"""A stand-in ``claude`` executable and a bridge served on top of it.

The stand-in replays a reply recorded from the real CLI
(tests/cli/data/claude_cli) and logs how it was called.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import httpx
from cogniverse_cli.teacher_bridge import API_KEY_ENV, BridgeSettings

RECORDINGS = Path(__file__).resolve().parents[1] / "cli" / "data" / "claude_cli"
TOKEN = "bridge-test-token"

STAND_IN = """#!{python}
import json, os, pathlib, sys, time

argv = sys.argv[1:]
plan = json.loads(pathlib.Path(os.environ["BRIDGE_TEST_PLAN"]).read_text())
log = pathlib.Path(os.environ["BRIDGE_TEST_LOG"])
prompt = sys.stdin.read()
at = argv.index("--system-prompt-file") + 1
system = pathlib.Path(argv[at]).read_text()
argv[at] = "<system>"


def note(event):
    with log.open("a") as out:
        out.write(json.dumps(event) + "\\n")


note({{"event": "start", "pid": os.getpid(), "argv": argv, "stdin": prompt,
      "system": system, "cwd": os.getcwd(), "cwd_entries": os.listdir("."),
      "api_key": os.environ.get("ANTHROPIC_API_KEY"), "at": time.time()}})
if plan["mode"] == "hang":
    time.sleep(120)
time.sleep(plan.get("delay", 0))
note({{"event": "end", "pid": os.getpid(), "at": time.time()}})
if plan["mode"] == "garbage":
    sys.stderr.write("boom")
    print("not a result")
else:
    reply = dict(plan["reply"])
    if plan["mode"] == "echo":
        reply["result"] = prompt
    print(json.dumps(reply))
sys.exit(plan.get("exit", 0))
"""


class StandIn:
    """A ``claude`` executable that answers as ``plan`` says."""

    def __init__(self, root: Path) -> None:
        self.bin_dir = root / "bin"
        self.bin_dir.mkdir()
        self.path = self.bin_dir / "claude"
        self.path.write_text(STAND_IN.format(python=sys.executable))
        self.path.chmod(0o755)
        self.plan_file = root / "plan.json"
        self.log_file = root / "calls.jsonl"
        self.work_dir = root / "work"
        self.work_dir.mkdir()
        self.env = {
            "BRIDGE_TEST_PLAN": str(self.plan_file),
            "BRIDGE_TEST_LOG": str(self.log_file),
        }

    def plan(self, mode: str = "reply", reply: dict | None = None, **rest) -> None:
        self.plan_file.write_text(json.dumps({"mode": mode, "reply": reply, **rest}))

    def events(self) -> list[dict]:
        if not self.log_file.exists():
            return []
        return [json.loads(line) for line in self.log_file.read_text().splitlines()]

    def calls(self) -> list[dict]:
        return [
            {
                key: event[key]
                for key in ("argv", "stdin", "system", "cwd", "cwd_entries")
            }
            for event in self.events()
            if event["event"] == "start"
        ]

    def settings(self, **overrides) -> BridgeSettings:
        values = dict(
            cli=str(self.path),
            model="sonnet",
            effort="medium",
            token=TOKEN,
            work_dir=self.work_dir,
            env=self.env,
        )
        return BridgeSettings(**{**values, **overrides})


def recording(name: str) -> dict:
    return json.loads((RECORDINGS / f"{name}.json").read_text())


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def serving_bridge(
    stand_in: StandIn | None, token_file: Path, *options: str
) -> Iterator[str]:
    """``cogniverse teacher-bridge serve`` with the stand-in as its ``claude``,
    or the ``claude`` on PATH when there is none; yields the server's root
    URL."""
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k != API_KEY_ENV}
    if stand_in is not None:
        env.update(stand_in.env)
        env["PATH"] = f"{stand_in.bin_dir}{os.pathsep}{os.environ['PATH']}"
    server = subprocess.Popen(
        [
            str(Path(sys.executable).parent / "cogniverse"),
            "teacher-bridge",
            "serve",
            "--port",
            str(port),
            "--token-file",
            str(token_file),
            *options,
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if server.poll() is not None or time.monotonic() > deadline:
                server.kill()
                raise AssertionError(
                    f"the bridge did not start: {server.stdout.read().decode()}"
                )
            time.sleep(0.2)
        yield base
    finally:
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
            server.wait(timeout=20)
