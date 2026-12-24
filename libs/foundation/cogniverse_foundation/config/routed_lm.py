"""Typed failures for a chat completion sent through the semantic router.

The router preserves the upstream's HTTP status, so the status is the
contract: 401/403 is a credential or tenant refusal, 429 a quota, 5xx an
outage, 404 an upstream with nothing deployed for the routed model, and any
other 4xx the router refusing the request cogniverse built. One 400 is not the
router's: the model endpoint refusing a request larger than its context
window, which litellm raises as its own ``ContextWindowExceededError``.
litellm collapses several of those onto one exception class -- a 403 from the
upstream and a 400 from the router both arrive as ``BadRequestError`` -- so a
caller reading the litellm class alone cannot tell "this tenant may not use
this model" from "cogniverse sent something the router would not accept".

``RoutedLM`` classifies each failure by the status and the error ``code`` the
provider sent, both read from the exception's typed fields, and raises one of
the classes below chained from the original. Every one names the tenant, the
tier and the routed model alias the call was made for. A timeout or a refused
connection answers no status at all and is an ``UpstreamUnavailable``. A 404
is an ``UpstreamNotServing``, and the calls after it fail fast with the same
class until the endpoint is rechecked
(``cogniverse_foundation.config.lm_endpoint_availability``).

The router does not report which decision it selected on a failed call (the
``x-vsr-selected-decision`` header is present only on an answered request, and
litellm does not carry response headers onto its exceptions), so the routing
inputs are what travels with the error.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Optional

import openai
from opentelemetry import trace

from cogniverse_foundation.config.body_bounded_lm import BodyBoundedLM
from cogniverse_foundation.config.lm_deadline import current_lm_call_deadline
from cogniverse_foundation.config.lm_endpoint_availability import (
    LMEndpoint,
    LMEndpointNotServing,
)
from cogniverse_foundation.config.request_body import (
    http_status_of,
    messages_from,
    request_body_metrics,
)
from cogniverse_foundation.config.semantic_router import record_served_model
from cogniverse_foundation.config.token_budget import (
    TOKENIZE_TIMEOUT_SECONDS,
    ContextWindowUnavailableError,
    Messages,
    PromptAllowance,
    TokenBudget,
    combined_allowance,
    resolve_context_window,
    shared_served_message_counter,
)
from cogniverse_foundation.telemetry.request_degradation import record_degradation
from cogniverse_foundation.telemetry.span_contract import (
    LLM_TIER_DEGRADED_ATTRIBUTE,
    LLM_UPSTREAM_EXCEPTION_TYPE_ATTRIBUTE,
    LLM_UPSTREAM_STATUS_ATTRIBUTE,
    PRO_MODEL_UNAVAILABLE,
)

logger = logging.getLogger(__name__)


# Tokens held back from a routed prompt's allowance: the router renders the
# request with its own reasoning switch, which the endpoint's ``/tokenize``
# count does not include.
ROUTED_PROMPT_MARGIN_TOKENS = 32


@dataclass(frozen=True, slots=True)
class ServingEndpoint:
    """A model endpoint the router serves a routed model from.

    ``request_timeout`` is how long reading its window or a count on its
    ``/tokenize`` may take: as long as a completion from it may, so a cold
    endpoint is waited for rather than refused.
    """

    api_base: str
    model: str
    context_window: Optional[int] = None
    num_retries: int = 1
    request_timeout: float = TOKENIZE_TIMEOUT_SECONDS

    def allowance(self, reserved_output: int) -> PromptAllowance:
        """What a prompt may weigh here with ``reserved_output`` completion
        tokens reserved: the served (else declared) window less those and
        ``ROUTED_PROMPT_MARGIN_TOKENS``, counted through ``/tokenize``."""
        window = resolve_context_window(
            self.api_base,
            declared=self.context_window,
            model=self.model,
            timeout_seconds=self.request_timeout,
        )
        return PromptAllowance(
            budget=TokenBudget(
                model=self.model,
                context_window=window.tokens,
                reserved_output=reserved_output,
            ),
            count_tokens=shared_served_message_counter(
                self.api_base,
                self.model,
                retries=self.num_retries,
                timeout_seconds=self.request_timeout,
            ),
            margin=ROUTED_PROMPT_MARGIN_TOKENS,
        )


class RoutedLMCallFailed(RuntimeError):
    """A routed chat completion produced no completion.

    Never raised directly -- a caller catches this to mean "no answer" and one
    of the subclasses to decide whether to retry, re-credential or give up.
    """

    def __init__(
        self,
        summary: str,
        *,
        status: Optional[int],
        router_code: Optional[str],
        tenant_id: str,
        tier: str,
        routed_model: str,
        endpoint: Optional[str] = None,
        deadline_s: Optional[float] = None,
    ) -> None:
        detail = (
            f"{summary}: tenant={tenant_id} tier={tier} "
            f"routed_model={routed_model} status={status} "
            f"router_code={router_code}"
        )
        if deadline_s is not None:
            detail += f" endpoint={endpoint} deadline_s={deadline_s:.2f}"
        super().__init__(detail)
        self.endpoint = endpoint
        self.deadline_s = deadline_s
        self.summary = summary
        self.status = status
        self.router_code = router_code
        self.tenant_id = tenant_id
        self.tier = tier
        self.routed_model = routed_model


class UpstreamAuthRejected(RoutedLMCallFailed):
    """The model endpoint refused the credentials (401) or this tenant (403)."""


class UpstreamRateLimited(RoutedLMCallFailed):
    """The model endpoint refused the request for quota reasons (429)."""


class UpstreamUnavailable(RoutedLMCallFailed):
    """The model endpoint did not answer: 5xx, a reset, or a timeout."""


class UpstreamNotServing(UpstreamUnavailable):
    """Nothing is deployed at the model endpoint for the routed model (404).

    ``failed_fast`` is True when the call was refused without being sent,
    because an earlier call already got the 404; ``recheck_in_s`` is how long
    until one call rechecks the endpoint.
    """

    def __init__(
        self, summary: str, *, failed_fast: bool, recheck_in_s: float, **fields: Any
    ) -> None:
        super().__init__(summary, **fields)
        self.args = (
            f"{self.args[0]} failed_fast={failed_fast} recheck_in_s={recheck_in_s:.1f}",
        )
        self.failed_fast = failed_fast
        self.recheck_in_s = recheck_in_s


class RouterDecodeFailed(RoutedLMCallFailed):
    """The router would not accept the request cogniverse sent (other 4xx)."""


class ContextWindowExceeded(RoutedLMCallFailed):
    """The prompt and the completion it reserves overflow the model's window.

    ``context_window``, ``prompt_tokens`` and ``requested_output_tokens`` are
    what the model endpoint reported, ``None`` for one it did not report.
    ``prompt_tokens`` is a lower bound when the endpoint stops counting at the
    window.
    """

    def __init__(
        self,
        summary: str,
        *,
        context_window: Optional[int],
        prompt_tokens: Optional[int],
        requested_output_tokens: Optional[int],
        **fields: Any,
    ) -> None:
        super().__init__(summary, **fields)
        self.args = (
            f"{self.args[0]} context_window={context_window} "
            f"prompt_tokens={prompt_tokens} "
            f"requested_output_tokens={requested_output_tokens}",
        )
        self.context_window = context_window
        self.prompt_tokens = prompt_tokens
        self.requested_output_tokens = requested_output_tokens


_CONTEXT_WINDOW = re.compile(r"maximum context length is (\d+) tokens")
_PROMPT_TOKENS = re.compile(
    r"prompt contains at least (\d+) input tokens|\((\d+) in the messages"
)
_REQUESTED_OUTPUT = re.compile(r"requested (\d+) output tokens|(\d+) in the completion")


def _reported(pattern: re.Pattern[str], text: str) -> Optional[int]:
    match = pattern.search(text)
    if match is None:
        return None
    return int(next(group for group in match.groups() if group is not None))


_SUMMARIES = {
    ContextWindowExceeded: "the request does not fit the model's context window",
    UpstreamAuthRejected: "the model endpoint rejected the credentials or the tenant",
    UpstreamRateLimited: "the model endpoint refused the request for quota",
    UpstreamUnavailable: "the model endpoint did not answer",
    UpstreamNotServing: "the model endpoint has nothing deployed for the routed model",
    RouterDecodeFailed: "the semantic router would not accept the request",
}


def router_error_code(exc: BaseException) -> Optional[str]:
    """The provider's own error ``code`` for a failed call, or ``None``.

    Read from the exception's ``code`` field, which litellm fills from the
    provider's error body, never matched out of the message. litellm fills it
    with the stringified status when the provider sent none, which is not a
    code.
    """
    code = getattr(exc, "code", None)
    status = http_status_of(exc)
    if isinstance(code, str) and code and code != str(status):
        return code
    return None


def classify_routed_failure(
    exc: BaseException,
    *,
    tenant_id: str,
    tier: str,
    routed_model: str,
    endpoint: Optional[str] = None,
    deadline_s: Optional[float] = None,
) -> Optional[RoutedLMCallFailed]:
    """The typed failure for ``exc``, or ``None`` when it is not a call failure.

    A call made under a caller's deadline (``deadline_s``) also names the
    endpoint and that deadline.

    Anything that is not a provider/transport error -- a bug in cogniverse's
    own assembly, a cancellation -- returns ``None`` so it propagates as
    itself instead of being reported as an endpoint fault.
    """
    if isinstance(exc, LMEndpointNotServing):
        return UpstreamNotServing(
            _SUMMARIES[UpstreamNotServing],
            failed_fast=exc.failed_fast,
            recheck_in_s=exc.recheck_in_s,
            status=exc.status,
            router_code=None,
            tenant_id=tenant_id,
            tier=tier,
            routed_model=routed_model,
            endpoint=endpoint,
            deadline_s=deadline_s,
        )
    if not isinstance(exc, openai.APIError):
        return None
    from litellm.exceptions import ContextWindowExceededError

    status = http_status_of(exc)
    if isinstance(exc, ContextWindowExceededError):
        reported = str(exc)
        return ContextWindowExceeded(
            _SUMMARIES[ContextWindowExceeded],
            context_window=_reported(_CONTEXT_WINDOW, reported),
            prompt_tokens=_reported(_PROMPT_TOKENS, reported),
            requested_output_tokens=_reported(_REQUESTED_OUTPUT, reported),
            status=status,
            router_code=router_error_code(exc),
            tenant_id=tenant_id,
            tier=tier,
            routed_model=routed_model,
            endpoint=endpoint,
            deadline_s=deadline_s,
        )
    if isinstance(exc, openai.APIConnectionError):
        # A timeout or a refused/reset connection: no status was answered, and
        # the one litellm stamps on (408 / 500) is synthetic.
        kind: type[RoutedLMCallFailed] = UpstreamUnavailable
    elif status in (401, 403):
        kind = UpstreamAuthRejected
    elif status == 429:
        kind = UpstreamRateLimited
    elif status is not None and status >= 500:
        kind = UpstreamUnavailable
    elif status is not None:
        kind = RouterDecodeFailed
    else:
        kind = UpstreamUnavailable
    return kind(
        _SUMMARIES[kind],
        status=status,
        router_code=router_error_code(exc),
        tenant_id=tenant_id,
        tier=tier,
        routed_model=routed_model,
        endpoint=endpoint,
        deadline_s=deadline_s,
    )


# Failures a second attempt can plausibly answer. A refused credential, a
# forbidden tenant, a request the router will not accept, one larger than the
# model's window and an endpoint with nothing deployed answer the same way
# every time, so retrying one only doubles
# the latency and the load: ``UpstreamNotServing`` is never retried.
RETRYABLE = (UpstreamRateLimited, UpstreamUnavailable)

# Teacher failures a pro call answers from the student instead: an outage the
# status names, a timeout (408), a transport failure (500 or no status), and a
# teacher with nothing deployed (``UpstreamNotServing``).
_STUDENT_ELIGIBLE_STATUSES = (None, 408, 500, 502, 503, 504)


_request_degradation: ContextVar[dict[str, Any] | None] = ContextVar(
    "routed_lm_degradation", default=None
)


@contextmanager
def tier_degradation_context() -> Iterator[dict[str, Any]]:
    """Collect degradation fields for one response, including worker-thread calls."""
    metadata: dict[str, Any] = {}
    token = _request_degradation.set(metadata)
    try:
        yield metadata
    finally:
        _request_degradation.reset(token)


def _record_degradation(failure: RoutedLMCallFailed) -> dict[str, Any]:
    metadata = {
        LLM_TIER_DEGRADED_ATTRIBUTE: PRO_MODEL_UNAVAILABLE,
        LLM_UPSTREAM_STATUS_ATTRIBUTE: failure.status,
        LLM_UPSTREAM_EXCEPTION_TYPE_ATTRIBUTE: type(failure).__name__,
    }
    trace.get_current_span().set_attributes(
        {key: value for key, value in metadata.items() if value is not None}
    )
    request = _request_degradation.get()
    if request is not None:
        request.update(metadata)
    record_degradation(PRO_MODEL_UNAVAILABLE, f"{type(failure).__name__}: {failure}")
    logger.warning("pro model unavailable; trying the student: %s", failure)
    return metadata


def _annotate_completion(response, metadata: dict[str, Any]):
    return response.model_copy(update=metadata)


# The request header the router's response cache takes its controls from
# (``request_controls`` in charts/cogniverse/files/semantic-router/config.yaml).
ROUTER_CACHE_CONTROL_HEADER = "x-vsr-cache-control"


class RoutedLM(BodyBoundedLM):
    """A ``dspy.LM`` addressing the semantic router that names its failures.

    Carries the routing inputs of the request so a failure says which tenant,
    tier and routed model it belongs to, and owns the retry policy: the
    endpoint's ``num_retries`` applies only to statuses a retry can answer.

    ``served_by`` names every model endpoint the router may serve this LM's
    calls from on its tier; it is empty when which endpoints is not known.
    ``prompt_allowance`` is then what a prompt may weigh to fit each of them,
    counted with each one's tokenizer. ``student_endpoint`` serves the vision
    entry this LM hands image-bearing calls to and the student a pro call
    falls back to.
    """

    def __init__(
        self,
        model: str,
        *,
        tenant_id: str,
        tier: str,
        vision_model: str | None = None,
        student_model: str | None = None,
        served_by: tuple[ServingEndpoint, ...] = (),
        student_endpoint: ServingEndpoint | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, **kwargs)
        self.tenant_id = tenant_id
        self.tier = tier
        self.served_by = served_by
        student_served_by = (student_endpoint,) if student_endpoint else ()
        # The endpoint's retry allowance, spent here rather than inside
        # litellm, which retries by status class and would re-send a rejected
        # credential.
        self.call_attempts = self.num_retries + 1
        self.num_retries = 0
        self._student: RoutedLM | None = None
        if tier == "pro" and student_model and student_model != model:
            self._student = RoutedLM(
                student_model,
                tenant_id=tenant_id,
                tier=tier,
                served_by=student_served_by,
                **{**kwargs, "num_retries": 0},
            )
        self._vision: RoutedLM | None = None
        if vision_model and vision_model != model:
            self._vision = RoutedLM(
                vision_model,
                tenant_id=tenant_id,
                tier=tier,
                served_by=student_served_by,
                **kwargs,
            )

    def availability_endpoint(self) -> LMEndpoint:
        """The router address and routed model, per tier: each tier may
        resolve the model to a different upstream."""
        return LMEndpoint(
            api_base=self.kwargs.get("api_base"), model=self.model, route=self.tier
        )

    def prompt_allowance(self) -> Optional[PromptAllowance]:
        """What a prompt may weigh to fit every endpoint serving this LM's calls.

        ``None`` when ``served_by`` is empty. Otherwise each endpoint's window
        less the completion this LM reserves and ``ROUTED_PROMPT_MARGIN_TOKENS``,
        counted through its ``/tokenize`` and combined
        (``combined_allowance``).

        Raises:
            ContextWindowUnavailableError: a serving endpoint publishes no
                window and declares none, or this LM reserves no completion.
        """
        if not self.served_by:
            return None
        reserved = self.kwargs.get("max_tokens") or self.kwargs.get(
            "max_completion_tokens"
        )
        if not reserved:
            raise ContextWindowUnavailableError(
                f"{self.model} reserves no completion tokens, so the input "
                f"allowance of {', '.join(e.model for e in self.served_by)} "
                f"is undefined"
            )
        return combined_allowance(
            [endpoint.allowance(int(reserved)) for endpoint in self.served_by]
        )

    def prompt_allowance_for(self, messages: Messages) -> Optional[PromptAllowance]:
        """The allowance of the entry ``messages`` are sent on: the vision
        entry's for a request carrying image parts, else this LM's."""
        return self._carrier(None, messages).prompt_allowance()

    def _carrier(self, prompt, messages):
        if self._vision is None:
            return self
        if request_body_metrics(messages_from(prompt, messages)).image_part_count:
            return self._vision
        return self

    def _classified(self, exc: BaseException) -> Optional[RoutedLMCallFailed]:
        deadline = current_lm_call_deadline()
        failure = classify_routed_failure(
            exc,
            tenant_id=self.tenant_id,
            tier=self.tier,
            routed_model=self.model,
            endpoint=self.kwargs.get("api_base"),
            deadline_s=None if deadline is None else deadline.budget_s,
        )
        if isinstance(failure, UpstreamNotServing) and failure.failed_fast:
            logger.warning("routed LM call not sent: %s", failure)
        elif failure is not None:
            logger.error("routed LM call failed: %s", failure)
        return failure

    def _stop_past_deadline(self, failure: RoutedLMCallFailed) -> None:
        """No further attempt once the caller's deadline is spent."""
        deadline = current_lm_call_deadline()
        if deadline is not None and deadline.expired:
            raise self._deadline_exceeded(deadline) from failure

    def _can_use_student(self, failure: RoutedLMCallFailed) -> bool:
        return (
            self._student is not None
            and isinstance(failure, UpstreamUnavailable)
            and (
                isinstance(failure, UpstreamNotServing)
                or failure.status in _STUDENT_ELIGIBLE_STATUSES
            )
        )

    def _retryable(self, failure: RoutedLMCallFailed, attempt: int) -> bool:
        return (
            isinstance(failure, RETRYABLE)
            and not isinstance(failure, UpstreamNotServing)
            and attempt < self.call_attempts
        )

    def _fresh_reply_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """The router caches replies too; this request asks for a new one."""
        headers = {
            **(self.kwargs.get("extra_headers") or {}),
            **(kwargs.get("extra_headers") or {}),
            ROUTER_CACHE_CONTROL_HEADER: "max-age=0",
        }
        return {**kwargs, "extra_headers": headers}

    def forward(self, prompt=None, messages=None, **kwargs):
        carrier = self._carrier(prompt, messages)
        if carrier is not self:
            return carrier.forward(prompt=prompt, messages=messages, **kwargs)
        for attempt in range(1, self.call_attempts + 1):
            try:
                response = super().forward(prompt=prompt, messages=messages, **kwargs)
                record_served_model(response)
                return response
            except Exception as exc:
                failure = self._classified(exc)
                if failure is None:
                    raise
                self._stop_past_deadline(failure)
                if self._can_use_student(failure):
                    metadata = _record_degradation(failure)
                    response = self._student.forward(
                        prompt=prompt,
                        messages=messages,
                        **{"cache": self.cache, **kwargs},
                    )
                    return _annotate_completion(response, metadata)
                if self._retryable(failure, attempt):
                    continue
                raise failure from exc

    async def aforward(self, prompt=None, messages=None, **kwargs):
        carrier = self._carrier(prompt, messages)
        if carrier is not self:
            return await carrier.aforward(prompt=prompt, messages=messages, **kwargs)
        for attempt in range(1, self.call_attempts + 1):
            try:
                response = await super().aforward(
                    prompt=prompt, messages=messages, **kwargs
                )
                record_served_model(response)
                return response
            except Exception as exc:
                failure = self._classified(exc)
                if failure is None:
                    raise
                self._stop_past_deadline(failure)
                if self._can_use_student(failure):
                    metadata = _record_degradation(failure)
                    response = await self._student.aforward(
                        prompt=prompt,
                        messages=messages,
                        **{"cache": self.cache, **kwargs},
                    )
                    return _annotate_completion(response, metadata)
                if self._retryable(failure, attempt):
                    continue
                raise failure from exc
