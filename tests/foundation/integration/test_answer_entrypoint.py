"""Written answers through the real router on the answer entry.

The router is the stack's twin of the chart (``_sr_stack/sr-config.yaml``,
pinned equal to the chart's rendered recipes). Every assertion reads what the
router and the backends did: the decision named on the answered response, the
model and reasoning flag the stub backend reflects, and the requests each
backend recorded.
"""

from __future__ import annotations

import json
import subprocess
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

from cogniverse_foundation.config.routed_lm import UpstreamUnavailable
from cogniverse_foundation.config.semantic_router import (
    create_routed_lm,
    resolve_semantic_router_headers,
)
from cogniverse_foundation.config.unified_config import (
    LLMEndpointConfig,
    SemanticRouterConfig,
)

pytestmark = pytest.mark.integration

_CALL_SITE = "cited_answer_agent"

_DECISION = {
    "pro": "answer-pro",
    "free": "answer-free",
    "default": "answer-base",
}


def _config(stack) -> SemanticRouterConfig:
    return SemanticRouterConfig(enabled=True, semantic_router_url=stack["base_url"])


def _post(stack, tenant_id: str, tier: str, prompt: str) -> requests.Response:
    config = _config(stack)
    response = requests.post(
        f"{stack['base_url'].rstrip('/')}/chat/completions",
        json={
            "model": config.answer_model.split("/", 1)[1],
            "messages": [{"role": "user", "content": prompt}],
        },
        headers=resolve_semantic_router_headers(config, tenant_id, tier),
        timeout=30,
    )
    assert response.status_code == 200, response.text[:400]
    return response


def _reflected(response: requests.Response) -> dict:
    return json.loads(response.json()["choices"][0]["message"]["content"])


def _lm(stack, tier: str, tenant_id: str, timeout: float = 10.0):
    lm = create_routed_lm(
        LLMEndpointConfig(
            model="unused",
            api_base="http://unused:1/v1",
            num_retries=1,
            request_timeout=timeout,
        ),
        _config(stack),
        tenant_id=tenant_id,
        tier=tier,
        call_site=_CALL_SITE,
    )
    lm.cache = False
    return lm


def _received(stack, prompts) -> dict[str, Counter]:
    """How often each backend received each of ``prompts``."""
    counts = {}
    for backend, container in (
        ("student", "stub_container"),
        ("teacher", "teacher_container"),
    ):
        result = subprocess.run(
            [
                "docker",
                "exec",
                stack[container],
                "python",
                "-c",
                "import urllib.request; print(urllib.request.urlopen("
                "'http://127.0.0.1:8000/requests').read().decode())",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        records = json.loads(result.stdout)["requests"]
        counts[backend] = Counter(
            r["prompt"] for r in records if r["prompt"] in prompts
        )
    return counts


@pytest.mark.parametrize("tier", sorted(_DECISION))
def test_every_tier_is_served_the_teacher_with_reasoning_off(
    semantic_router_stack, tier
):
    response = _post(
        semantic_router_stack,
        f"answer-{tier}-{uuid.uuid4()}",
        tier,
        f"answer: when the gate was repaired {uuid.uuid4()}",
    )
    reflected = _reflected(response)
    assert response.headers["x-vsr-selected-decision"] == _DECISION[tier]
    assert (
        reflected["served_model"],
        reflected["reasoning"],
        reflected["backend_tag"],
    ) == ("pro-reasoning", False, "teacher")


@pytest.mark.parametrize("tier", sorted(_DECISION))
def test_the_production_lm_reaches_the_teacher(semantic_router_stack, tier):
    lm = _lm(semantic_router_stack, tier, f"answer-lm-{tier}-{uuid.uuid4()}")
    prompt = f"answer: who signed the lease {uuid.uuid4()}"
    out = lm(prompt)
    item = out[0] if isinstance(out, list) else out
    reflected = json.loads(item.get("text") if isinstance(item, dict) else item)
    assert lm.model == "openai/cogniverse-answer"
    assert (
        reflected["served_model"],
        reflected["reasoning"],
        reflected["backend_tag"],
        reflected["echo"],
    ) == ("pro-reasoning", False, "teacher", prompt)


@pytest.mark.parametrize("tier", sorted(_DECISION))
@pytest.mark.parametrize("fault,status", [("status:503", 503), ("trickle:5", 408)])
def test_a_teacher_failure_raises_and_never_reaches_the_student(
    semantic_router_stack, tier, fault, status
):
    prompt = f"TEACHER_FAULT:{fault}|{uuid.uuid4()}"
    tenant = f"answer-fault-{tier}-{uuid.uuid4()}"
    lm = _lm(
        semantic_router_stack,
        tier,
        tenant,
        timeout=2.0 if fault.startswith("trickle") else 10.0,
    )
    with pytest.raises(UpstreamUnavailable) as raised:
        lm.forward(prompt=prompt)
    assert (
        raised.value.tenant_id,
        raised.value.tier,
        raised.value.routed_model,
        raised.value.status,
    ) == (tenant, tier, "openai/cogniverse-answer", status)
    # One retry is the endpoint's allowance: the teacher saw both attempts,
    # the student none.
    assert _received(semantic_router_stack, {prompt}) == {
        "student": Counter(),
        "teacher": Counter({prompt: 2}),
    }


def test_concurrent_answers_each_get_their_own_reply(semantic_router_stack):
    """Sixteen tenants ask at once through one barrier; each reply echoes its
    own request and each request reached the teacher once."""
    callers = 16
    barrier = threading.Barrier(callers)
    prompts = [f"answer: concurrent probe {i} {uuid.uuid4()}" for i in range(callers)]

    def ask(i: int) -> dict:
        lm = _lm(semantic_router_stack, "default", f"answer-conc-{i}-{uuid.uuid4()}")
        barrier.wait(timeout=30)
        out = lm(prompts[i])
        item = out[0] if isinstance(out, list) else out
        return json.loads(item.get("text") if isinstance(item, dict) else item)

    with ThreadPoolExecutor(max_workers=callers) as pool:
        replies = list(pool.map(ask, range(callers)))

    assert [reply["echo"] for reply in replies] == prompts
    assert {reply["backend_tag"] for reply in replies} == {"teacher"}
    assert len({reply["call_index"] for reply in replies}) == callers
    assert _received(semantic_router_stack, set(prompts)) == {
        "student": Counter(),
        "teacher": Counter(prompts),
    }
