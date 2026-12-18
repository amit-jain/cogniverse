"""The runtime's /docs page shows every operation its OpenAPI document lists.

The page loads Swagger UI from jsDelivr. Under a floating ``@5`` the page
changed whenever upstream published a release, and swagger-ui-dist 5.33.0
onward stops rendering this runtime's document after its first two tags
(14 of 189 operations) with no error, so the runtime pins exact versions of
Swagger UI and ReDoc.
"""

from __future__ import annotations

import re
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from playwright.sync_api import sync_playwright

from cogniverse_runtime.main import REDOC_VERSION, SWAGGER_UI_VERSION, app

pytestmark = [pytest.mark.integration]

CDN = "https://cdn.jsdelivr.net/npm"
METHODS = {"get", "put", "post", "delete", "patch", "head", "options", "trace"}


@pytest.fixture(scope="module")
def runtime_url():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 60
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError(f"runtime app did not start on {url}")
        time.sleep(0.1)
    yield url
    server.should_exit = True
    thread.join(timeout=30)


def _script_and_style_urls(html: str) -> list[str]:
    return re.findall(r'(?:src|href)="(https://[^"]+)"', html)


def test_the_pins_are_exact_versions():
    assert (SWAGGER_UI_VERSION, REDOC_VERSION) == ("5.32.15", "2.5.4")


def test_docs_page_loads_the_pinned_swagger_ui(runtime_url):
    html = httpx.get(f"{runtime_url}/docs", timeout=30).text
    assert _script_and_style_urls(html) == [
        f"{CDN}/swagger-ui-dist@5.32.15/swagger-ui.css",
        "https://fastapi.tiangolo.com/img/favicon.png",
        f"{CDN}/swagger-ui-dist@5.32.15/swagger-ui-bundle.js",
    ]
    assert "url: '/openapi.json'" in html
    assert "oauth2RedirectUrl: window.location.origin + '/docs/oauth2-redirect'" in html


@pytest.mark.asyncio
async def test_docs_page_honours_the_public_prefix():
    """Behind a path prefix the page fetches the document under that prefix."""
    transport = httpx.ASGITransport(app=app, root_path="/service")
    async with httpx.AsyncClient(
        transport=transport, base_url="http://runtime"
    ) as client:
        html = (await client.get("/service/docs")).text
    assert "url: '/service/openapi.json'" in html
    assert (
        "oauth2RedirectUrl: window.location.origin + '/service/docs/oauth2-redirect'"
        in html
    )


def test_oauth2_redirect_page_is_served(runtime_url):
    response = httpx.get(f"{runtime_url}/docs/oauth2-redirect", timeout=30)
    assert response.status_code == 200
    assert "<title>Swagger UI: OAuth2 Redirect</title>" in response.text


def test_redoc_page_loads_the_pinned_redoc(runtime_url):
    html = httpx.get(f"{runtime_url}/redoc", timeout=30).text
    assert f'src="{CDN}/redoc@2.5.4/bundles/redoc.standalone.js"' in html
    assert 'spec-url="/openapi.json"' in html


def test_docs_page_renders_every_operation_the_document_lists(runtime_url):
    spec = httpx.get(f"{runtime_url}/openapi.json", timeout=60).json()
    expected = sorted(
        f"{method.upper()} {path}"
        for path, item in spec["paths"].items()
        for method in item
        if method in METHODS
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            errors: list[str] = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(f"{runtime_url}/docs")
            page.wait_for_function(
                "(n) => document.querySelectorAll('.opblock').length >= n",
                arg=len(expected),
                timeout=60_000,
            )
            rendered = page.evaluate(
                """() => [...document.querySelectorAll('.opblock')].map(o =>
                    o.querySelector('.opblock-summary-method').innerText + ' ' +
                    o.querySelector('.opblock-summary-path').getAttribute('data-path'))"""
            )
        finally:
            browser.close()

    assert errors == []
    assert sorted(rendered) == expected
