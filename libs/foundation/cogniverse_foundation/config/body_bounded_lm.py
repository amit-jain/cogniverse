"""A dspy.LM that reports what every request weighs on the wire."""

from __future__ import annotations

import logging
from typing import Any, Optional

import dspy
import openai
from dspy.lm15 import LM15Error
from dspy.utils.exceptions import LMError
from opentelemetry import trace

from cogniverse_foundation.common.tenant_utils import canonical_tenant_id
from cogniverse_foundation.config.lm_deadline import (
    LMCallDeadline,
    LMCallDeadlineExceeded,
    current_lm_call_deadline,
    deadline_bound_openai_client,
)
from cogniverse_foundation.config.lm_endpoint_availability import (
    NOT_SERVING_STATUS,
    LMEndpoint,
    LMEndpointNotServing,
    lm_endpoint_availability,
)
from cogniverse_foundation.config.lm_output_budget import budgeted_call_kwargs
from cogniverse_foundation.config.lm_response_cache import (
    TenantScopedLMCache,
    lm_response_cache,
    reply_cut_off,
    request_cache_key,
)
from cogniverse_foundation.config.request_body import (
    LLM_REQUEST_BODY_LIMIT_BYTES,
    http_status_of,
    messages_from,
    request_body_metrics,
)
from cogniverse_foundation.config.token_budget import (
    TOKENIZE_TIMEOUT_SECONDS,
    ContextWindowUnavailableError,
    Messages,
    PromptAllowance,
    TokenBudget,
    resolve_context_window,
    shared_served_message_counter,
)
from cogniverse_foundation.telemetry.span_contract import LLM_REASKED_ATTRIBUTE

logger = logging.getLogger(__name__)

# A reply constrained to JSON may hold any number of blanks between its parts,
# and a small model can write nothing else until its output limit. A reply that
# runs out of room mid-text ends in a few at most.
BLANK_TAIL_CHARS = 100


def lost_to_blanks(response: Any) -> bool:
    """Whether the LM filled the rest of its output limit with blanks."""
    if not reply_cut_off(response):
        return False
    content = response.choices[0].message.content or ""
    return len(content) - len(content.rstrip()) >= BLANK_TAIL_CHARS


def provider_exception(exc: BaseException) -> BaseException:
    """The provider's own exception under dspy's ``LMError`` wrapping, else ``exc``.

    dspy raises its ``LMError`` from an lm15 error raised from the exception
    litellm raised; callers classify on the latter.
    """
    current = exc
    while isinstance(current, (LMError, LM15Error)) and current.__cause__ is not None:
        current = current.__cause__
    if isinstance(current, (LMError, LM15Error)):
        return exc
    return current


def _stamp_not_serving(error: LMEndpointNotServing) -> LMEndpointNotServing:
    """Record a not-serving endpoint on the span the call ran under."""
    trace.get_current_span().set_attributes(error.span_attributes())
    return error


class BodyBoundedLM(dspy.LM):
    """Measure requests and cache responses under the bound canonical tenant.

    DSPy's caches are disabled. An unbound LM reaches the provider each time,
    unless the endpoint answered 404 inside the recheck window
    (``lm_endpoint_availability``): then the call raises
    ``LMEndpointNotServing`` without being sent.

    ``declared_context_window`` is the window the endpoint's configuration
    declares, budgeted against when the endpoint publishes none.
    """

    def __init__(
        self,
        model: str,
        *,
        cache_tenant_id: str | None = None,
        response_cache: TenantScopedLMCache | None = None,
        response_cache_enabled: bool = True,
        declared_context_window: int | None = None,
        **kwargs: Any,
    ) -> None:
        if cache_tenant_id:
            if kwargs.get("cache", False):
                raise ValueError(
                    f"{model} binds cache_tenant_id={cache_tenant_id!r} and "
                    f"cache=True; a tenant-scoped LM is served from "
                    f"TenantScopedLMCache and DSPy's shared cache is off"
                )
        kwargs["cache"] = False
        kwargs.setdefault("engine", "litellm")
        super().__init__(model, **kwargs)
        # Plain attributes, never dspy kwargs: everything in self.kwargs is
        # forwarded to litellm as a request parameter.
        self.cache_tenant_id = (
            canonical_tenant_id(cache_tenant_id) if cache_tenant_id else None
        )
        self.response_cache = (
            response_cache
            if response_cache is not None or self.cache_tenant_id is None
            else lm_response_cache()
        )
        self.response_cache_enabled = response_cache_enabled
        self.declared_context_window = declared_context_window

    def for_tenant(self, tenant_id: str) -> "BodyBoundedLM":
        """This LM, answering for ``tenant_id``.

        The process-global LM a runtime configures at startup serves every
        tenant. Binding it per request is what puts the tenant in the response
        cache key on the direct-to-backend path, where no routing header
        carries one.
        """
        canonical = canonical_tenant_id(tenant_id)
        if self.cache_tenant_id == canonical:
            return self
        bound = self.copy(
            cache_tenant_id=canonical,
            cache=False,
            response_cache_enabled=self.response_cache_enabled,
        )
        if bound.response_cache is None:
            bound.response_cache = lm_response_cache()
        return bound

    def _report(self, messages: list[dict[str, Any]]) -> str:
        metrics = request_body_metrics(messages)
        detail = (
            f"model={self.model} body_bytes={metrics.body_bytes} "
            f"image_parts={metrics.image_part_count} "
            f"image_bytes={metrics.image_part_bytes} "
            f"text_bytes={metrics.text_bytes} "
            f"limit={LLM_REQUEST_BODY_LIMIT_BYTES}"
        )
        logger.debug("LM request body: %s", detail)
        return detail

    def _reraise(self, exc: BaseException, detail: str) -> None:
        if isinstance(exc, openai.APIConnectionError):
            # No response arrived; the status litellm stamps on is its own.
            return
        status = http_status_of(exc)
        if status is not None and 400 <= status < 500:
            logger.error("LM rejected the request %d: %s", status, detail)

    def cache_key(
        self, messages: list[dict[str, Any]], call_kwargs: dict[str, Any]
    ) -> str:
        """The key this call is stored under for the bound tenant."""
        request = {
            "model": self.model,
            "messages": messages,
            **{
                key: value
                for key, value in {**self.kwargs, **call_kwargs}.items()
                if key != "cache"
            },
        }
        return request_cache_key(self.cache_tenant_id, request)

    def _deadline_exceeded(self, deadline: LMCallDeadline) -> LMCallDeadlineExceeded:
        return deadline.exceeded(endpoint=self.kwargs.get("api_base"), model=self.model)

    def _refuse_past_deadline(self) -> Optional[LMCallDeadline]:
        """The bound deadline, or raise once it is spent."""
        deadline = current_lm_call_deadline()
        if deadline is not None and deadline.expired:
            raise self._deadline_exceeded(deadline)
        return deadline

    def _within_deadline(self, kwargs: dict[str, Any]) -> None:
        """Refuse a request once its caller's deadline is spent. An
        OpenAI-compatible request goes through the client that sends it with
        the time left at that moment as its timeout.

        A streamed request is sent by an async client on the stream's event
        loop, which the shared sync client cannot serve; its caller holds it
        to the deadline by cancelling the stream."""
        deadline = self._refuse_past_deadline()
        if dspy.settings.send_stream is not None:
            return
        api_base = self.kwargs.get("api_base")
        if deadline is None or not api_base or not self.model.startswith("openai/"):
            return
        kwargs["client"] = deadline_bound_openai_client(
            api_base, self.kwargs.get("api_key")
        )

    def availability_endpoint(self) -> LMEndpoint:
        """The endpoint this LM's calls are tracked under."""
        return LMEndpoint(api_base=self.kwargs.get("api_base"), model=self.model)

    def prompt_allowance(self) -> Optional[PromptAllowance]:
        """What a prompt may weigh at the endpoint this LM calls, or ``None``
        for an LM that names no ``api_base``.

        The endpoint's served window (else ``declared_context_window``) less
        the completion this LM reserves, counted through the endpoint's
        ``/tokenize`` with this LM's retries; reading the window and counting
        wait up to this LM's request timeout (``TOKENIZE_TIMEOUT_SECONDS``
        when it sets none).

        Raises:
            ContextWindowUnavailableError: the endpoint publishes no window
                and none is declared, or this LM reserves no completion.
        """
        api_base = self.kwargs.get("api_base")
        if not api_base:
            return None
        reserved = self.kwargs.get("max_tokens") or self.kwargs.get(
            "max_completion_tokens"
        )
        if not reserved:
            raise ContextWindowUnavailableError(
                f"{self.model} reserves no completion tokens, so the input "
                f"allowance of its context window is undefined"
            )
        timeout = float(self.kwargs.get("timeout") or TOKENIZE_TIMEOUT_SECONDS)
        window = resolve_context_window(
            api_base,
            declared=self.declared_context_window,
            model=self.model,
            timeout_seconds=timeout,
        )
        return PromptAllowance(
            budget=TokenBudget(
                model=self.model,
                context_window=window.tokens,
                reserved_output=int(reserved),
            ),
            count_tokens=shared_served_message_counter(
                api_base,
                self.model,
                retries=int(self.num_retries or 0),
                timeout_seconds=timeout,
            ),
        )

    def prompt_allowance_for(self, messages: Messages) -> Optional[PromptAllowance]:
        """What ``messages`` may weigh at the endpoint this LM would send them
        to (``prompt_allowance``)."""
        return self.prompt_allowance()

    def _admit(self, endpoint: LMEndpoint) -> Optional[object]:
        try:
            return lm_endpoint_availability().admit(endpoint)
        except LMEndpointNotServing as refused:
            raise _stamp_not_serving(refused) from None

    def _observe_failure(
        self, endpoint: LMEndpoint, original: BaseException
    ) -> Optional[LMEndpointNotServing]:
        """Record what a failed call says about the endpoint; the error to
        raise instead when it says nothing is deployed there."""
        status = http_status_of(original)
        if isinstance(original, openai.APIStatusError):
            if status == NOT_SERVING_STATUS:
                return _stamp_not_serving(
                    lm_endpoint_availability().not_serving(endpoint, status)
                )
            if status is not None and status >= 500:
                lm_endpoint_availability().failed(
                    endpoint, status=status, failure=type(original).__name__
                )
        elif isinstance(original, openai.APIConnectionError):
            lm_endpoint_availability().failed(
                endpoint, status=None, failure=type(original).__name__
            )
        return None

    def _upstream(self, messages: list[dict[str, Any]], **kwargs):
        detail = self._report(messages)
        kwargs["cache"] = False
        self._within_deadline(kwargs)
        endpoint = self.availability_endpoint()
        probe = self._admit(endpoint)
        try:
            response = super().forward(messages=messages, **kwargs)
        except Exception as exc:
            original = provider_exception(exc)
            deadline = current_lm_call_deadline()
            if (
                deadline is not None
                and deadline.expired
                and isinstance(original, openai.APITimeoutError)
            ):
                # The client hung up at the caller's deadline: the endpoint
                # neither rejected the request nor failed it.
                raise self._deadline_exceeded(deadline) from original
            not_serving = self._observe_failure(endpoint, original)
            if not_serving is not None:
                raise not_serving from original
            self._reraise(original, detail)
            if original is not exc:
                raise original
            raise
        finally:
            lm_endpoint_availability().release(endpoint, probe)
        lm_endpoint_availability().answered(endpoint)
        return response

    async def _aupstream(self, messages: list[dict[str, Any]], **kwargs):
        detail = self._report(messages)
        kwargs["cache"] = False
        self._refuse_past_deadline()
        endpoint = self.availability_endpoint()
        probe = self._admit(endpoint)
        try:
            response = await super().aforward(messages=messages, **kwargs)
        except Exception as exc:
            original = provider_exception(exc)
            not_serving = self._observe_failure(endpoint, original)
            if not_serving is not None:
                raise not_serving from original
            self._reraise(original, detail)
            if original is not exc:
                raise original
            raise
        finally:
            lm_endpoint_availability().release(endpoint, probe)
        lm_endpoint_availability().answered(endpoint)
        return response

    def _fresh_reply_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """``kwargs`` for a request no cache upstream may answer."""
        return kwargs

    def _asks_again(self, response: Any) -> bool:
        """Whether to send the request once more, recorded on the call's span.

        A streamed reply has already reached its reader, so it stands."""
        if dspy.settings.send_stream is not None or not lost_to_blanks(response):
            return False
        logger.warning(
            "%s filled its reply with blanks up to its output limit; asking once more",
            self.model,
        )
        trace.get_current_span().set_attribute(LLM_REASKED_ATTRIBUTE, True)
        return True

    def _reply(self, messages: list[dict[str, Any]], **kwargs):
        response = self._upstream(messages, **kwargs)
        if self._asks_again(response):
            return self._upstream(messages, **self._fresh_reply_kwargs(kwargs))
        return response

    async def _areply(self, messages: list[dict[str, Any]], **kwargs):
        response = await self._aupstream(messages, **kwargs)
        if self._asks_again(response):
            return await self._aupstream(messages, **self._fresh_reply_kwargs(kwargs))
        return response

    def forward(self, prompt=None, messages=None, **kwargs):
        assembled = messages_from(prompt, messages)
        use_response_cache = kwargs.pop("cache", self.response_cache_enabled)
        kwargs = budgeted_call_kwargs(self.kwargs, kwargs)
        if self.cache_tenant_id is None or not use_response_cache:
            return self._reply(assembled, **kwargs)
        deadline = current_lm_call_deadline()
        try:
            return self.response_cache.get_or_call(
                self.cache_key(assembled, kwargs),
                lambda: self._reply(assembled, **kwargs),
                tenant_id=self.cache_tenant_id,
                model=self.model,
                wait_s=None if deadline is None else deadline.remaining_s(),
            )
        except TimeoutError as exc:
            if deadline is None or isinstance(exc, LMCallDeadlineExceeded):
                raise
            raise self._deadline_exceeded(deadline) from exc

    async def aforward(self, prompt=None, messages=None, **kwargs):
        assembled = messages_from(prompt, messages)
        use_response_cache = kwargs.pop("cache", self.response_cache_enabled)
        kwargs = budgeted_call_kwargs(self.kwargs, kwargs)
        if self.cache_tenant_id is None or not use_response_cache:
            return await self._areply(assembled, **kwargs)
        deadline = current_lm_call_deadline()
        try:
            return await self.response_cache.aget_or_call(
                self.cache_key(assembled, kwargs),
                lambda: self._areply(assembled, **kwargs),
                tenant_id=self.cache_tenant_id,
                model=self.model,
                wait_s=None if deadline is None else deadline.remaining_s(),
            )
        except TimeoutError as exc:
            if deadline is None or isinstance(exc, LMCallDeadlineExceeded):
                raise
            raise self._deadline_exceeded(deadline) from exc
