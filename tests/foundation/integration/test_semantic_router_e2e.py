"""Real-boundary integration test for semantic routing through a live router.

This exercises the actual system boundary: cogniverse's own
``apply_semantic_routing`` + ``create_dspy_lm`` path, sending real chat
completions through Envoy -> vLLM Semantic Router -> a reflecting stub backend.
It does NOT mock the router — the assertions read what the stub reflects back
about the request the router actually forwarded, and the router's own
``x-vsr-*`` response headers name the recipe, decision and model it selected,
so they prove the router's decisions (tenant-tier gating, model + reasoning
selection, header handling) end to end.

The ``semantic_router_stack`` fixture (``conftest.py``) launches and tears down
the whole stack itself via ``docker run`` — no compose file, no manual startup.

Routing model: cogniverse sends the tenant identity (x-authz-user-id) + tier
(x-authz-user-groups); the router picks the model + reasoning from the tier
alone, whatever the prompt says:
  * base tier -> ``base-default``: basic-chat, no reasoning
  * free tier -> ``free-default``: basic-chat, no reasoning
  * pro tier  -> ``pro-default``: pro-reasoning, reasoning allowed

The identity headers stop at the router: no model backend receives them.

Picking a model means the router rebuilds the request body from its own
parsed struct, so every field cogniverse sends has to survive that round
trip. ``response_format`` is the one with teeth: agents bind their DSPy
signature to a server-enforced ``json_schema``, and a router that keeps only
``{"type": "json_schema"}`` makes the backend reject the request outright.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dspy
import pytest
import requests
import yaml
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.semantic_router import (
    apply_semantic_routing,
    create_routed_lm,
    resolve_semantic_router_headers,
)
from cogniverse_foundation.config.unified_config import (
    DEFAULT_ROUTER_TIER,
    LLMEndpointConfig,
    RouterTier,
    SemanticRouterConfig,
)
from cogniverse_foundation.dspy.structured_json_adapter import signature_response_format
from cogniverse_foundation.telemetry.span_contract import LLM_SERVED_MODEL_ATTRIBUTE
from tests.utils.semantic_router_stack import (
    CHART_VALUES,
    TEACHER_CLUSTER,
    render_envoy_config,
)


@pytest.fixture(scope="module")
def sr_base_url(semantic_router_stack) -> str:
    """Envoy base URL from the self-launched semantic-router stack."""
    return semantic_router_stack["base_url"]


# The tiers these tenants are on. In production each comes from the tenant's
# stored attribute (``cogniverse_foundation.config.tenant_tiers``); here the
# router, not the store, is the boundary under test.
_TIERS = {
    "pro-tenant": "pro",
    "free-tenant": "free",
    "another-free-tenant": "free",
}


def _tier_for(tenant_id: str) -> RouterTier:
    """The tier this file puts on the wire for ``tenant_id``.

    Every request the suite sends resolves its tier here, so the tier the
    header seam requires is bound in one place. An unmapped tenant raises
    rather than defaulting: a tier silently downgraded to the cheapest one
    picks a different routing decision, and a decision-crossed request still
    satisfies a cache assertion that only asked for ``upstream``.
    """
    if tenant_id not in _TIERS:
        raise KeyError(f"no tier mapped for {tenant_id!r}; add it to _TIERS")
    return _TIERS[tenant_id]


def _semantic_router_config(base_url: str) -> SemanticRouterConfig:
    return SemanticRouterConfig(enabled=True, semantic_router_url=base_url)


def _base_tier_config(base_url: str) -> SemanticRouterConfig:
    """A tenant with no stored tier, which is every tenant until an operator
    sets one: the request then carries ``DEFAULT_ROUTER_TIER``."""
    return SemanticRouterConfig(enabled=True, semantic_router_url=base_url)


_ROUTER_RECEIPT_HEADERS = {
    "recipe": "x-vsr-selected-recipe",
    "decision": "x-vsr-selected-decision",
    "model": "x-vsr-selected-model",
    "path": "x-vsr-response-path",
}


def _routed_call(
    base_url: str,
    tenant_id: str,
    prompt: str,
    *,
    tier: RouterTier | None = None,
) -> tuple[dict, dict]:
    """Route a real completion through the production seam.

    Returns the stub's reflection and the router's receipt for the call: the
    recipe, decision and model it selected and the path the answer came by.
    """
    endpoint = LLMEndpointConfig(model="openai/auto", api_base="http://unused:1/v1")
    routed = apply_semantic_routing(
        endpoint=endpoint,
        config=_semantic_router_config(base_url),
        tenant_id=tenant_id,
        tier=tier if tier is not None else _tier_for(tenant_id),
        call_site="summarizer_agent",
    )
    lm = create_dspy_lm(routed)
    lm.cache = False
    out = lm(prompt)
    answered = lm.history[-1]["response"]._hidden_params["additional_headers"]
    item = out[0] if isinstance(out, list) else out
    # In reasoning mode dspy returns a dict ({"text", "reasoning"}) rather than
    # a bare string; the stub's reflection payload is the message content.
    content = (
        item.get("text") or item.get("content") if isinstance(item, dict) else item
    )
    receipt = {
        name: answered[f"llm_provider-{header}"]
        for name, header in _ROUTER_RECEIPT_HEADERS.items()
    }
    return json.loads(content), receipt


def _call(base_url: str, tenant_id: str, prompt: str) -> dict:
    """Route a real completion through the router; return the stub's reflection."""
    reflected, _ = _routed_call(base_url, tenant_id, prompt)
    return reflected


def _identity_headers(reflected: dict) -> dict:
    """The caller-identity headers the backend received with the request."""
    return {
        name: value
        for name, value in reflected["routing_headers"].items()
        if name.startswith("x-authz-")
    }


_TECHNICAL = (
    "Write a recursive algorithm to balance a binary search tree and "
    "analyze its worst-case time complexity"
)
_NON_TECHNICAL = "what's a fun weekend activity?"

# The recipe the ``auto`` alias enters on.
_AUTO_RECIPE = "default"

_STACK_ROUTER_CONFIG = Path(__file__).parent / "_sr_stack" / "sr-config.yaml"


def _response_cache_plugin() -> dict:
    """The response-cache policy the stack's router is running.

    Read from the config the container mounts rather than restated, so a
    changed header name or mode reaches these tests instead of being asserted
    against a copy of the old contract.
    """
    decisions = [
        decision
        for recipe in yaml.safe_load(_STACK_ROUTER_CONFIG.read_text())["recipes"]
        for decision in recipe["decisions"]
    ]
    assert len(decisions) == 12
    policies = [
        plugin["configuration"]
        for decision in decisions
        for plugin in decision["plugins"]
        if plugin["type"] == "response_cache"
    ]
    assert policies == [policies[0]] * len(decisions)
    return policies[0]


def _chat_body(prompt: str, **fields) -> dict:
    """The body the runtime's routed endpoint puts on the wire, minus DSPy.

    ``routed_model`` is what ``apply_semantic_routing`` stamps; litellm sends
    it without the provider prefix.
    """
    routed_model = _semantic_router_config("http://unused").routed_model
    return {
        "model": routed_model.split("/")[-1],
        "messages": [{"role": "user", "content": prompt}],
        **fields,
    }


def _post(
    base_url: str, tenant_id: str, body: dict, *, cache_control: str | None = None
) -> requests.Response:
    """One completion through Envoy carrying the production authz headers."""
    config = _semantic_router_config(base_url)
    headers = dict(
        resolve_semantic_router_headers(config, tenant_id, _tier_for(tenant_id)) or {}
    )
    if cache_control is not None:
        headers[_response_cache_plugin()["request_controls"]["header"]] = cache_control
    response = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json=body,
        headers=headers,
        timeout=30,
    )
    assert response.status_code == 200, response.text[:400]
    return response


def _reflected(response: requests.Response) -> dict:
    return json.loads(response.json()["choices"][0]["message"]["content"])


def _served_from(response: requests.Response) -> str:
    """``cache`` or ``upstream`` - the router's own account of the path."""
    return response.headers["x-vsr-response-path"]


def test_the_shipped_default_tier_matches_a_decision(sr_base_url):
    """The tier a stock deployment emits must reach a routing decision.

    A tenant with no stored tier carries ``DEFAULT_ROUTER_TIER``, which is
    every tenant until an operator sets one. A tier no group is bound for
    matches no decision: the router logs ``No decision matched`` and serves
    ``providers.defaults.model``, which is also basic-chat, so the decision
    the router names is the observable that tells the two apart.
    """
    assert resolve_semantic_router_headers(
        _base_tier_config(sr_base_url), "unmapped-tenant", DEFAULT_ROUTER_TIER
    ) == {"x-authz-user-id": "unmapped-tenant", "x-authz-user-groups": "default"}
    reflected, receipt = _routed_call(
        sr_base_url,
        "unmapped-tenant",
        "summarise this paragraph",
        tier=DEFAULT_ROUTER_TIER,
    )

    assert receipt == {
        "recipe": _AUTO_RECIPE,
        "decision": "base-default",
        "model": "basic-chat",
        "path": "upstream",
    }
    assert reflected["served_model"] == "basic-chat"
    assert reflected["reasoning"] is False


def test_the_tier_header_selects_the_decision_and_no_identity_reaches_the_backend(
    sr_base_url,
):
    """The router reads the tier from ``x-authz-user-groups`` and drops both
    identity headers before the request leaves for a model backend."""
    assert resolve_semantic_router_headers(
        _semantic_router_config(sr_base_url), "pro-tenant", _tier_for("pro-tenant")
    ) == {"x-authz-user-id": "pro-tenant", "x-authz-user-groups": "pro"}
    reflected, receipt = _routed_call(sr_base_url, "pro-tenant", "hello there")
    assert receipt["decision"] == "pro-default"
    assert _identity_headers(reflected) == {}


@pytest.mark.parametrize("prompt", [_TECHNICAL, _NON_TECHNICAL])
def test_free_tier_routes_to_basic_model_without_reasoning(sr_base_url, prompt):
    reflected, receipt = _routed_call(sr_base_url, "free-tenant", prompt)
    assert receipt == {
        "recipe": _AUTO_RECIPE,
        "decision": "free-default",
        "model": "basic-chat",
        "path": "upstream",
    }
    assert reflected["served_model"] == "basic-chat"
    assert reflected["reasoning"] is False


@pytest.mark.parametrize("prompt", [_TECHNICAL, _NON_TECHNICAL])
def test_pro_tier_routes_to_the_reasoning_model_whatever_the_prompt(
    sr_base_url, prompt
):
    """One decision serves every pro free-form call with reasoning allowed:
    a prompt full of technical terms and one with none select the same one."""
    reflected, receipt = _routed_call(sr_base_url, "pro-tenant", prompt)
    assert receipt == {
        "recipe": _AUTO_RECIPE,
        "decision": "pro-default",
        "model": "pro-reasoning",
        "path": "upstream",
    }
    assert reflected["served_model"] == "pro-reasoning"
    assert reflected["reasoning"] is True
    assert reflected["echo"] == prompt


def _teacher_route_match() -> tuple[str, str]:
    """The (header, value) the chart's Envoy routes to the teacher cluster on.

    Read from the same rendered data plane the stack runs, so the header the
    router sets and the value Envoy matches are never restated here.
    """
    document = yaml.safe_load(render_envoy_config())
    listener = document["static_resources"]["listeners"][0]
    routes = listener["filter_chains"][0]["filters"][0]["typed_config"]["route_config"][
        "virtual_hosts"
    ][0]["routes"]
    (teacher,) = [r for r in routes if r["route"]["cluster"] == TEACHER_CLUSTER]
    (header,) = teacher["match"]["headers"]
    return header["name"], header["string_match"]["exact"]


_IMAGE_PART = {
    "type": "image_url",
    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
}


class TestImageBearingCallsStayOnTheMultimodalStudent:
    """The teacher is a text-only model (Qwen3-14B-AWQ answers 400
    "is not a multimodal model" to any image part), so a routed call that
    carries an image part enters on the vision entry and the student answers
    it for every tier; the same tenant's text-only call still reaches the
    teacher."""

    def _routed(self, base_url: str, tenant: str):
        lm = create_routed_lm(
            LLMEndpointConfig(model="openai/auto", api_base="http://unused:1/v1"),
            _semantic_router_config(base_url),
            tenant,
            _tier_for(tenant),
            call_site="summarizer_agent",
        )
        lm.cache = False
        return lm

    def _reflection(self, out) -> dict:
        item = out[0] if isinstance(out, list) else out
        content = (
            item.get("text") or item.get("content") if isinstance(item, dict) else item
        )
        return json.loads(content)

    def test_a_pro_call_with_an_image_part_is_answered_by_the_student(
        self, sr_base_url
    ):
        header, teacher_value = _teacher_route_match()
        lm = self._routed(sr_base_url, "pro-tenant")
        reflected = self._reflection(
            lm(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is in this picture"},
                            _IMAGE_PART,
                        ],
                    }
                ]
            )
        )
        assert reflected["served_model"] == "basic-chat"
        assert reflected["routing_headers"][header] == "basic-chat"
        assert reflected["routing_headers"][header] != teacher_value
        assert reflected["backend_tag"] == "student"

    def test_the_same_tenants_text_only_call_still_reaches_the_teacher(
        self, sr_base_url
    ):
        header, teacher_value = _teacher_route_match()
        lm = self._routed(sr_base_url, "pro-tenant")
        reflected = self._reflection(lm("what colour is the sky, in words"))
        assert reflected["served_model"] == "pro-reasoning"
        assert reflected["routing_headers"][header] == teacher_value
        assert reflected["backend_tag"] == "teacher"


class TestEachCatalogModelIsAnsweredByItsOwnBackend:
    """pro-reasoning is bound to the teacher backend and basic-chat to the
    student. The router names the model it chose in a header and Envoy routes
    on it, so which stub answers is the observable - ``served_model`` alone
    would pass with both models on one backend."""

    def test_a_pro_free_form_call_is_answered_by_the_teacher(self, sr_base_url):
        header, value = _teacher_route_match()
        reflected = _reflected(
            _post(sr_base_url, "pro-tenant", _chat_body("what colour is the sky"))
        )
        assert reflected["served_model"] == "pro-reasoning"
        assert reflected["routing_headers"][header] == value
        assert reflected["backend_tag"] == "teacher"

    def test_a_free_call_is_answered_by_the_student(self, sr_base_url):
        header, value = _teacher_route_match()
        reflected = _reflected(
            _post(sr_base_url, "free-tenant", _chat_body("what colour is the sky"))
        )
        assert reflected["served_model"] == "basic-chat"
        assert reflected["routing_headers"][header] == "basic-chat"
        assert reflected["routing_headers"][header] != value
        assert reflected["backend_tag"] == "student"


_SR_STACK_CONFIG = Path(__file__).resolve().parent / "_sr_stack" / "sr-config.yaml"


def _provider_model_id(catalog_model: str) -> str:
    """The served model name the stack's router sends the backend for a catalog model."""
    models = yaml.safe_load(_SR_STACK_CONFIG.read_text())["providers"]["models"]
    (model,) = [entry for entry in models if entry["name"] == catalog_model]
    return model["provider_model_id"]


class TestTheRoutedLmRecordsTheServedModel:
    """The completion's ``model`` field is the backend's own account of what
    answered. The routed LM stamps it on the span it was called under, so a
    tier change is observable in telemetry - not only in the router's log."""

    def test_each_tier_stamps_the_model_its_backend_served(self, sr_base_url):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("served-model-test")
        config = _semantic_router_config(sr_base_url)
        for tenant in ("pro-tenant", "free-tenant"):
            lm = create_routed_lm(
                LLMEndpointConfig(model="openai/auto", api_base="http://unused:1/v1"),
                config,
                tenant,
                _tier_for(tenant),
                call_site="summarizer_agent",
            )
            lm.cache = False
            with tracer.start_as_current_span(f"agent.call.{tenant}"):
                lm(f"what colour is the sky ({tenant})")
        served = [
            (span.name, span.attributes[LLM_SERVED_MODEL_ATTRIBUTE])
            for span in exporter.get_finished_spans()
        ]
        assert served == [
            ("agent.call.pro-tenant", _provider_model_id("pro-reasoning")),
            ("agent.call.free-tenant", _provider_model_id("basic-chat")),
        ]
        assert _provider_model_id("pro-reasoning") != _provider_model_id("basic-chat")


def test_the_semantic_cache_never_answers_one_tenant_from_another(sr_base_url):
    """Two tenants on the SAME tier, byte-identical prompt.

    Every routing decision attaches the router's response cache
    (``plugins: - type: response_cache`` on each decision in
    ``charts/cogniverse/files/semantic-router/config.yaml``) at
    ``scope: user``, which partitions entries by the tenant identity in
    ``x-authz-user-id``. Same tier means the same decision and the same cache,
    and an identical prompt means an identical request fingerprint, so the
    partition is the only thing keeping the two apart.

    The stub numbers the calls that reached it, so a crossed answer shows up
    as the second tenant getting the first tenant's call back from the cache -
    which is a tenant isolation failure, not a latency question.
    """
    prompt = "summarise the quarterly outlook for the northern region"

    first, first_receipt = _routed_call(sr_base_url, "free-tenant", prompt)
    second, second_receipt = _routed_call(sr_base_url, "another-free-tenant", prompt)

    # Same tier, so the decision (and its model) must be identical - the point
    # is that identity did not leak, not that routing differed.
    expected_receipt = {
        "recipe": _AUTO_RECIPE,
        "decision": "free-default",
        "model": "basic-chat",
        "path": "upstream",
    }
    assert first_receipt == expected_receipt
    assert second_receipt == expected_receipt
    assert second["call_index"] != first["call_index"]
    assert first["served_model"] == second["served_model"] == "basic-chat"


def test_concurrent_completions_each_get_their_own_routing(sr_base_url):
    """Queued routing decisions must still complete, not time out mid-decision.

    Every request's routing decision is one ext_proc exchange. Envoy cancels
    an exchange at its per-message deadline and answers 504 without ever
    reaching the backend, which is invisible to a one-request-at-a-time suite.
    """
    prompts = [f"tell me something interesting about topic {i}" for i in range(8)]
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        reflected = list(
            pool.map(lambda prompt: _call(sr_base_url, "free-tenant", prompt), prompts)
        )
    assert [item["echo"] for item in reflected] == prompts
    assert [item["served_model"] for item in reflected] == ["basic-chat"] * len(prompts)
    assert [item["reasoning"] for item in reflected] == [False] * len(prompts)


class _SchemaProbe(dspy.Signature):
    """Probe signature whose server-enforced schema must survive the router."""

    query: str = dspy.InputField(desc="text to label")
    entities: str = dspy.OutputField(desc="entities as text|type|confidence lines")


# What ``signature_response_format`` builds for ``_SchemaProbe``: the whole
# payload, written out, so a router that forwards a hollowed-out
# ``{"type": "json_schema"}`` cannot read as a pass.
_PROBE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "_SchemaProbe",
        "strict": True,
        "schema": {
            "type": "object",
            "title": "_SchemaProbe",
            "properties": {"entities": {"title": "Entities", "type": "string"}},
            "required": ["entities"],
            "additionalProperties": False,
        },
    },
}


def _call_with_response_format(
    base_url: str, tenant_id: str, prompt: str, response_format: dict
) -> dict:
    """Route a completion carrying ``response_format``; return the reflection."""
    endpoint = LLMEndpointConfig(model="openai/auto", api_base="http://unused:1/v1")
    routed = apply_semantic_routing(
        endpoint=endpoint,
        config=_semantic_router_config(base_url),
        tenant_id=tenant_id,
        tier=_tier_for(tenant_id),
        call_site="summarizer_agent",
    )
    lm = create_dspy_lm(routed)
    lm.cache = False
    out = lm(prompt, response_format=response_format)
    item = out[0] if isinstance(out, list) else out
    content = (
        item.get("text") or item.get("content") if isinstance(item, dict) else item
    )
    return json.loads(content)


def test_signature_response_format_is_the_probe_golden():
    """The probe's payload is what production builds, not a hand-written twin."""
    assert signature_response_format(_SchemaProbe) == _PROBE_RESPONSE_FORMAT


def test_json_schema_response_format_survives_the_router(sr_base_url):
    """The backend must receive the schema byte-for-byte, not just its type.

    ``served_model`` pins that the model-rewriting path ran on this request:
    that is the path that re-serializes the body, so a reflection showing the
    client's own ``auto`` would prove nothing about it.
    """
    reflected = _call_with_response_format(
        sr_base_url,
        "free-tenant",
        "label the entities in this sentence",
        signature_response_format(_SchemaProbe),
    )
    assert reflected["served_model"] == "basic-chat"
    assert reflected["response_format"] == _PROBE_RESPONSE_FORMAT


def test_request_without_response_format_stays_without_one(sr_base_url):
    """The router must not invent a response_format the client never sent."""
    reflected = _call(sr_base_url, "free-tenant", "label the entities in this sentence")
    assert reflected["served_model"] == "basic-chat"
    assert reflected["response_format"] is None


class TestTheResponseCacheReusesOnlyAnIdenticalRequest:
    """The router's per-decision cache, exercised against the real router.

    Every decision runs ``mode: exact``: a hit requires a SHA-256 match over
    the whole normalized request (messages, response_format, tools, sampling
    parameters, model) inside a partition keyed by the tenant identity. The
    stub's ``call_index`` counts requests that reached the backend, so a
    repeated index is the cache answering and a fresh one is an upstream call
    - which is what separates reuse from the backend answering twice.
    """

    def test_the_same_request_twice_is_answered_from_the_cache(self, sr_base_url):
        body = _chat_body("what is the northern outlook for the third quarter")

        first = _post(sr_base_url, "free-tenant", body)
        second = _post(sr_base_url, "free-tenant", body)

        assert _served_from(first) == "upstream"
        assert _served_from(second) == "cache"
        assert second.headers["x-vsr-selected-decision"] == "free-default"
        assert _reflected(second) == _reflected(first)

    def test_one_trailing_digit_apart_is_eight_separate_upstream_calls(
        self, sr_base_url
    ):
        """The shape that reddened this suite at ``similarity_threshold: 0.95``:
        eight prompts differing only by a trailing digit came back carrying
        each other's content."""
        prompts = [f"describe the state of affairs in region {i}" for i in range(8)]

        responses = [_post(sr_base_url, "free-tenant", _chat_body(p)) for p in prompts]
        reflected = [_reflected(response) for response in responses]

        assert [item["echo"] for item in reflected] == prompts
        assert [_served_from(response) for response in responses] == ["upstream"] * 8
        assert len({item["call_index"] for item in reflected}) == 8

    def test_the_same_prompt_with_and_without_a_schema_never_cross(self, sr_base_url):
        """A ``response_format`` is part of the key, so the request that sent
        none cannot be answered out of the entry written by the one that did.
        """
        prompt = "list the entities in this sentence and nothing else"
        schema = signature_response_format(_SchemaProbe)

        with_schema = _post(
            sr_base_url, "free-tenant", _chat_body(prompt, response_format=schema)
        )
        without_schema = _post(sr_base_url, "free-tenant", _chat_body(prompt))

        assert _reflected(with_schema)["response_format"] == _PROBE_RESPONSE_FORMAT
        assert _reflected(without_schema)["response_format"] is None
        assert _served_from(without_schema) == "upstream"
        assert (
            _reflected(without_schema)["call_index"]
            != _reflected(with_schema)["call_index"]
        )

    def test_two_tenants_asking_the_same_thing_each_reach_the_backend(
        self, sr_base_url
    ):
        """Same tier, so the same decision and the same cache; the partition is
        the tenant identity, and the stub numbers the calls that reached it,
        so a crossed answer repeats the first tenant's call."""
        body = _chat_body("compare last year's rainfall across the northern districts")

        first = _post(sr_base_url, "free-tenant", body)
        second = _post(sr_base_url, "another-free-tenant", body)

        assert first.request.headers["x-authz-user-id"] == "free-tenant"
        assert second.request.headers["x-authz-user-id"] == "another-free-tenant"
        # The tier the two share, pinned on the wire and in the decision the
        # router names: "same decision, same cache, different partition" is
        # read off the exchange rather than assumed. basic-chat is also what
        # the base tier serves, so served_model alone cannot tell a shared
        # tier from a dropped tier header.
        assert (
            first.request.headers["x-authz-user-groups"]
            == second.request.headers["x-authz-user-groups"]
            == _TIERS["free-tenant"]
            == _TIERS["another-free-tenant"]
        )
        assert (
            first.headers["x-vsr-selected-decision"]
            == second.headers["x-vsr-selected-decision"]
            == "free-default"
        )
        assert _served_from(second) == "upstream"
        assert _reflected(second)["call_index"] != _reflected(first)["call_index"]
        assert _reflected(first)["served_model"] == "basic-chat"
        assert _reflected(second)["served_model"] == "basic-chat"

    def test_the_same_prompt_at_a_different_temperature_is_a_separate_entry(
        self, sr_base_url
    ):
        """Generation parameters are part of the key: a cached answer sampled
        at one temperature must not be replayed for a request that asked for
        another."""
        prompt = "name one interesting property of the northern region"

        cold = _post(sr_base_url, "free-tenant", _chat_body(prompt, temperature=0.0))
        hot = _post(sr_base_url, "free-tenant", _chat_body(prompt, temperature=0.9))

        assert _reflected(cold)["temperature"] == 0.0
        assert _reflected(hot)["temperature"] == 0.9
        assert _served_from(hot) == "upstream"
        assert _reflected(hot)["call_index"] != _reflected(cold)["call_index"]

    def test_an_entry_older_than_the_accepted_age_is_refetched(self, sr_base_url):
        """Entry age bounds reuse. The shipped ``ttl_seconds`` is the ceiling;
        a request may narrow it with the one client directive the decision
        allows, and this drives that read path rather than reasoning about it.
        """
        body = _chat_body("how long does the northern region keep its records")
        allowed = _response_cache_plugin()["request_controls"]["allowed"]
        assert allowed == ["max-age"]

        stored = _post(sr_base_url, "free-tenant", body)
        fresh = _post(sr_base_url, "free-tenant", body, cache_control="max-age=30")
        time.sleep(2)
        aged = _post(sr_base_url, "free-tenant", body, cache_control="max-age=1")

        assert _served_from(fresh) == "cache"
        assert _reflected(fresh)["call_index"] == _reflected(stored)["call_index"]
        assert _served_from(aged) == "upstream"
        assert _reflected(aged)["call_index"] != _reflected(stored)["call_index"]

    def test_a_miss_stores_only_the_exact_entry(self, semantic_router_stack):
        """Exact mode never reads a similarity entry, so a miss must not write
        one: writing it embeds the whole prompt before Envoy gets the response
        back, which measured 18.5 s p50 at ~6k prompt tokens on a 2-CPU router
        (docker, chart-rendered config, stub backend, n=20)."""
        base_url = semantic_router_stack["base_url"]
        router = semantic_router_stack["router_container"]
        body = _chat_body("which districts reported the longest dry spell this year")

        before = _cache_operation_counts(router)
        response = _post(base_url, "free-tenant", body)
        after = _cache_operation_counts(router)

        assert _served_from(response) == "upstream"
        assert after["store_exact"] - before.get("store_exact", 0) == 1
        assert after.get("store_semantic", 0) - before.get("store_semantic", 0) == 0


_CACHE_OPERATION_COUNT = re.compile(
    r'^llm_response_cache_operation_duration_seconds_count\{[^}]*operation="(\w+)"'
    r"[^}]*\} (\S+)$"
)


def _cache_operation_counts(router_container: str) -> dict[str, float]:
    """The router's own response-cache operation counters, summed per operation.

    Read from its metrics listener inside the container, on the port the chart
    probes, so no port is published for it.
    """
    port = yaml.safe_load(CHART_VALUES.read_text())["semanticRouter"]["router"][
        "metricsPort"
    ]
    scrape = subprocess.run(
        [
            "docker",
            "exec",
            router_container,
            "python3",
            "-c",
            "import urllib.request; print(urllib.request.urlopen("
            f"'http://127.0.0.1:{port}/metrics', timeout=10).read().decode())",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout
    counts: dict[str, float] = {}
    for line in scrape.splitlines():
        match = _CACHE_OPERATION_COUNT.match(line)
        if match:
            counts[match[1]] = counts.get(match[1], 0) + float(match[2])
    return counts


def _classification_config(base_url: str) -> SemanticRouterConfig:
    return SemanticRouterConfig(enabled=True, semantic_router_url=base_url)


def _call_bounded(base_url: str, tenant_id: str, prompt: str) -> dict:
    """Route a bounded-output completion (the search agent's query rewrite is
    the shipped example) and return the stub's reflection."""
    endpoint = LLMEndpointConfig(model="openai/auto", api_base="http://unused:1/v1")
    routed = apply_semantic_routing(
        endpoint=endpoint,
        config=_classification_config(base_url),
        tenant_id=tenant_id,
        tier=_tier_for(tenant_id),
        call_site="search_agent",
    )
    assert routed.model == "openai/cogniverse-classification"
    lm = create_dspy_lm(routed)
    lm.cache = False
    out = lm(prompt)
    item = out[0] if isinstance(out, list) else out
    content = (
        item.get("text") or item.get("content") if isinstance(item, dict) else item
    )
    return json.loads(content)


def _post_bounded(base_url: str, tenant_id: str, prompt: str) -> requests.Response:
    config = _classification_config(base_url)
    body = {
        "model": config.classification_model.split("/")[-1],
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = dict(
        resolve_semantic_router_headers(config, tenant_id, _tier_for(tenant_id)) or {}
    )
    response = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json=body,
        headers=headers,
        timeout=30,
    )
    assert response.status_code == 200, response.text[:400]
    return response


class TestTheClassificationEntrypointRoutesOnTierAlone:
    """The bounded-output entry must reach a decision of its own recipe, pick
    that recipe's model for the tier, and keep the tier gate."""

    def test_free_tier_gets_the_basic_model(self, sr_base_url):
        reflected = _call_bounded(sr_base_url, "free-tenant", _TECHNICAL)
        assert reflected["served_model"] == "basic-chat"
        assert reflected["reasoning"] is False

    def test_pro_tier_stays_on_the_basic_model_with_reasoning_off(self, sr_base_url):
        """The auto alias serves a pro tenant pro-reasoning WITH reasoning;
        through the entrypoint a bounded call stays on the basic model for
        every tier, so it never crosses to the teacher and never pays for a
        reasoning trace."""
        reflected = _call_bounded(sr_base_url, "pro-tenant", _TECHNICAL)
        assert reflected["served_model"] == "basic-chat"
        assert reflected["reasoning"] is False

    def test_the_tier_selects_the_recipes_own_decision(self, sr_base_url):
        response = _post_bounded(sr_base_url, "pro-tenant", "rewrite: red jacket")
        assert response.request.headers["x-authz-user-id"] == "pro-tenant"
        assert response.request.headers["x-authz-user-groups"] == "pro"
        assert response.headers["x-vsr-selected-recipe"] == "classification"
        assert response.headers["x-vsr-selected-decision"] == "classification-pro"
        assert response.headers["x-vsr-selected-model"] == "basic-chat"
        assert _identity_headers(_reflected(response)) == {}

    def test_the_same_request_is_answered_from_the_cache(self, sr_base_url):
        """Naming a catalog model directly matches no decision and therefore
        runs no plugin. The entrypoint keeps the decision, so the response
        cache still applies."""
        prompt = "rewrite: a person lifting weights in a gym, bounded cache probe"
        first = _post_bounded(sr_base_url, "free-tenant", prompt)
        second = _post_bounded(sr_base_url, "free-tenant", prompt)
        assert _served_from(first) == "upstream"
        assert _served_from(second) == "cache"
        assert _reflected(first)["call_index"] == _reflected(second)["call_index"]

    def test_the_cache_never_answers_one_tenant_from_another(self, sr_base_url):
        prompt = "rewrite: quarterly outlook for the northern region, bounded"
        first = _post_bounded(sr_base_url, "free-tenant", prompt)
        second = _post_bounded(sr_base_url, "another-free-tenant", prompt)
        assert _served_from(first) == "upstream"
        assert _served_from(second) == "upstream"
        assert first.request.headers["x-authz-user-id"] == "free-tenant"
        assert second.request.headers["x-authz-user-id"] == "another-free-tenant"
        assert (
            first.headers["x-vsr-selected-decision"]
            == second.headers["x-vsr-selected-decision"]
            == "classification-free"
        )
        assert _reflected(first)["call_index"] != _reflected(second)["call_index"]


def test_sixteen_concurrent_identical_bounded_calls_make_one_upstream_call(
    sr_base_url,
):
    """Sixteen requests that are the same entry, byte for byte, issued at once.

    The cache's read-then-write is not atomic: without a single-flight lease
    every one of them misses, calls the backend, and writes the same entry, so
    a cold key costs N backend calls instead of one. The stub counts calls that
    reached it, so the invariant is countable rather than reasoned about.
    """
    prompt = f"rewrite: single-flight probe {time.time()}"
    with ThreadPoolExecutor(max_workers=16) as pool:
        responses = list(
            pool.map(
                lambda _: _post_bounded(sr_base_url, "free-tenant", prompt),
                range(16),
            )
        )
    reflected = [_reflected(response) for response in responses]
    assert [item["echo"] for item in reflected] == [prompt] * 16
    assert len({item["call_index"] for item in reflected}) == 1
    assert [item["served_model"] for item in reflected] == ["basic-chat"] * 16


def test_a_request_carrying_a_schema_never_shares_an_entry_with_one_that_does_not(
    sr_base_url,
):
    """The second half of the cache incident: a request that sent no
    ``response_format`` was answered out of an entry written by one that did,
    so it came back shaped to a schema it never asked for. ``mode: exact``
    keys on the whole normalised request, ``response_format`` included, so the
    two are separate entries and both reach the backend.
    """
    prompt = f"label this text for the schema probe {time.time()}"
    plain = _post(sr_base_url, "free-tenant", _chat_body(prompt))
    schema = _post(
        sr_base_url,
        "free-tenant",
        _chat_body(prompt, response_format=_PROBE_RESPONSE_FORMAT),
    )
    assert _served_from(plain) == "upstream"
    assert _served_from(schema) == "upstream"
    assert _reflected(plain)["response_format"] is None
    assert _reflected(schema)["response_format"] == _PROBE_RESPONSE_FORMAT
    assert _reflected(plain)["call_index"] != _reflected(schema)["call_index"]
