"""Recorded test services started at the same moment each get their own port."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler

import httpx

from tests.utils.recorded_endpoints import _bound_server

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
        server = _bound_server(_Named)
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
