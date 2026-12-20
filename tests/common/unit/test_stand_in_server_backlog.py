"""Test stand-in servers listen with a backlog that takes a concurrent burst.

``tests/conftest.py`` raises socketserver's listen backlog from 5 to 128 for
the test session; with 5, a concurrency test's burst of clients is reset on a
busy host. The raise is safe only while no product code serves through
socketserver, so that is pinned here too.
"""

import re
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

_STDLIB_SERVER = re.compile(
    r"^\s*(import socketserver|from socketserver import|import http\.server"
    r"|from http\.server import)|(HTTPServer|TCPServer)\("
)


def stdlib_server_lines(source: str) -> list[int]:
    """Line numbers of ``source`` that import or construct a stdlib server."""
    return [
        number
        for number, line in enumerate(source.splitlines(), start=1)
        if _STDLIB_SERVER.search(line)
    ]


def _listen_backlog(port: int) -> int:
    """The kernel's accept-queue limit for the socket listening on ``port``."""
    listed = subprocess.run(
        ["ss", "-ltnH", f"sport = :{port}"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.split()
    assert listed[:1] == ["LISTEN"], listed
    return int(listed[2])


def test_a_stand_in_server_listens_with_a_backlog_of_128():
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    try:
        assert _listen_backlog(server.server_address[1]) == 128
    finally:
        server.server_close()


def test_the_detector_finds_every_way_to_reach_a_stdlib_server():
    source = "\n".join(
        [
            "import socketserver",
            "from socketserver import ThreadingTCPServer",
            "import http.server",
            "from http.server import ThreadingHTTPServer",
            "server = http.server.ThreadingHTTPServer(address, Handler)",
            "server = socketserver.TCPServer(address, Handler)",
            "uvicorn.run(app, backlog=2048)",
            "# a comment about HTTPServer and socketserver",
        ]
    )
    assert stdlib_server_lines(source) == [1, 2, 3, 4, 5, 6]


def test_no_product_code_serves_through_socketserver():
    found = {}
    for root in ("libs", "scripts"):
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            lines = stdlib_server_lines(path.read_text(errors="replace"))
            if lines:
                found[str(path.relative_to(REPO_ROOT))] = lines
    assert found == {}
