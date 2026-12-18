"""Training's teacher LM built on ``cogniverse teacher-bridge serve``.

The bridge is the real server process; its ``claude`` is the stand-in that
replays recorded replies, so the request training sends is read back from
what the CLI was handed.
"""

from __future__ import annotations

import uuid

import litellm
import pytest
from cogniverse_cli.teacher_bridge import CLI_FLAGS

from cogniverse_foundation.config.bootstrap import INFERENCE_API_KEY_ENV
from cogniverse_foundation.config.unified_config import LLMConfig, LLMEndpointConfig
from cogniverse_runtime.optimization_cli import teacher_lm_or_raise
from tests.utils.claude_cli_stand_in import (
    TOKEN,
    StandIn,
    free_port,
    recording,
    serving_bridge,
)

pytestmark = [pytest.mark.integration, pytest.mark.ci_fast]

# What the chart renders for the teacher's key: the real one is the
# environment's inference key.
PLACEHOLDER = "placeholder-no-auth-needed"


def _config(base: str, model: str = "openai/sonnet") -> LLMConfig:
    teacher = LLMEndpointConfig(
        model=model,
        api_base=f"{base}/v1",
        api_key=PLACEHOLDER,
        temperature=0.7,
        max_tokens=2048,
        context_window=4096,
        request_timeout=60.0,
        num_retries=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    student = LLMEndpointConfig(model="openai/student", api_base=f"{base}/v1")
    return LLMConfig(primary=student, teacher=teacher)


@pytest.fixture
def bridge(tmp_path):
    stand_in = StandIn(tmp_path)
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n")
    with serving_bridge(stand_in, token_file) as base:
        yield stand_in, base


def test_the_teacher_lm_sends_the_inference_key_and_returns_the_clis_reply(
    bridge, monkeypatch
):
    stand_in, base = bridge
    stand_in.plan(mode="echo", reply=recording("text"))
    monkeypatch.setenv(INFERENCE_API_KEY_ENV, TOKEN)
    question = f"Which bird is {uuid.uuid4().hex}?"

    teacher = teacher_lm_or_raise(_config(base))
    replies = teacher(
        messages=[
            {"role": "system", "content": "Name birds."},
            {"role": "user", "content": question},
        ]
    )

    assert replies == [question]
    assert [
        (call["argv"], call["system"], call["stdin"]) for call in stand_in.calls()
    ] == [
        (
            [
                *CLI_FLAGS,
                "--model",
                "sonnet",
                "--effort",
                "medium",
                "--system-prompt-file",
                "<system>",
            ],
            "Name birds.",
            question,
        )
    ]


def test_a_wrong_inference_key_fails_the_call_before_the_cli_runs(bridge, monkeypatch):
    stand_in, base = bridge
    stand_in.plan(reply=recording("text"))
    monkeypatch.setenv(INFERENCE_API_KEY_ENV, "another-key")

    teacher = teacher_lm_or_raise(_config(base))
    with pytest.raises(litellm.AuthenticationError) as raised:
        teacher(messages=[{"role": "user", "content": uuid.uuid4().hex}])

    assert "a valid bearer token is required" in str(raised.value)
    assert stand_in.calls() == []


def test_a_teacher_model_the_bridge_does_not_serve_is_refused(bridge, monkeypatch):
    stand_in, base = bridge
    monkeypatch.setenv(INFERENCE_API_KEY_ENV, TOKEN)

    with pytest.raises(RuntimeError) as raised:
        teacher_lm_or_raise(_config(base, model="openai/opus"))

    assert str(raised.value) == (
        f"LLM teacher endpoint {base}/v1 serves 'sonnet' but the configured "
        "teacher model is 'openai/opus'; requests for an unserved model id "
        "are rejected"
    )
    assert stand_in.calls() == []


def test_a_bridge_that_is_not_running_is_refused(monkeypatch):
    monkeypatch.setenv(INFERENCE_API_KEY_ENV, TOKEN)
    base = f"http://127.0.0.1:{free_port()}"

    with pytest.raises(RuntimeError) as raised:
        teacher_lm_or_raise(_config(base))

    assert str(raised.value) == (
        f"LLM teacher endpoint {base}/v1 is unreachable; DSPy bootstrap "
        "requires it to generate demonstrations. Enable "
        "inference.vllm_llm_teacher and wait for the pod to report ready."
    )
