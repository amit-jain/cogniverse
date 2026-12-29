"""Every recorded test service of a test process gets a port of its own."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from tests.utils import stand_in_server as module
from tests.utils.stand_in_server import stand_in_server

SERVERS = 64


class _Named(BaseHTTPRequestHandler):
    def do_GET(self):
        body = str(self.server.server_address[1]).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_servers_started_at_once_bind_distinct_ports_and_answer_on_them():
    barrier = threading.Barrier(SERVERS)

    def start(_index):
        barrier.wait(timeout=30)
        server = stand_in_server(_Named)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    with ThreadPoolExecutor(max_workers=SERVERS) as pool:
        servers = list(pool.map(start, range(SERVERS)))
    try:
        ports = [server.server_address[1] for server in servers]
        assert len(set(ports)) == SERVERS
        assert [
            httpx.get(f"http://127.0.0.1:{port}/", timeout=10).text for port in ports
        ] == [str(port) for port in ports]
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def test_a_port_the_kernel_offers_again_is_not_handed_out_again(monkeypatch):
    held = [ThreadingHTTPServer(("127.0.0.1", 0), _Named) for _ in range(2)]
    used, fresh = [server.server_address[1] for server in held]
    for server in held:
        server.server_close()
    offered = iter([used, used, fresh])

    class Offered(ThreadingHTTPServer):
        def __init__(self, address, handler):
            super().__init__((address[0], next(offered)), handler)

    monkeypatch.setattr(module, "_handed_out", set())
    monkeypatch.setattr(module, "ThreadingHTTPServer", Offered)

    first = stand_in_server(_Named)
    first.server_close()
    second = stand_in_server(_Named)
    second.server_close()

    assert [first.server_address[1], second.server_address[1]] == [used, fresh]
    # The one refused was closed: its port can be bound.
    ThreadingHTTPServer(("127.0.0.1", used), _Named).server_close()
