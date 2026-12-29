"""The HTTP server a model's stand-in listens on."""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer

_handed_out: set[int] = set()
_handed_out_lock = threading.Lock()


def stand_in_server(handler) -> ThreadingHTTPServer:
    """A server on a loopback port the kernel picks at bind time, so servers
    started at once never contend for one, and that no earlier call in this
    process was given: LM clients are cached by address and keep their
    connections, so one made for an earlier server at that address would
    answer for this one."""
    refused: list[ThreadingHTTPServer] = []
    try:
        while True:
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            with _handed_out_lock:
                if port not in _handed_out:
                    _handed_out.add(port)
                    return server
            refused.append(server)
    finally:
        for server in refused:
            server.server_close()
