"""Mixin for agents that need RLM capabilities.

RLM (Recursive Language Models) enables near-infinite context processing.
This mixin provides query-configurable RLM inference for A/B testing.

Features:
    - Query-configurable RLM via RLMOptions
    - Optional EventQueue integration for real-time progress tracking
    - Cancellation support via CancellationToken
"""

import logging
import threading
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Dict, Optional

from cogniverse_agents.inference.rlm_inference import (
    RLMInference,
    RLMResult,
    rlm_endpoint,
    route_rlm_endpoint,
)
from cogniverse_core.agents.base import ConfigManagerAware
from cogniverse_core.agents.rlm_options import RLMOptions
from cogniverse_foundation.config.unified_config import LLMEndpointConfig

if TYPE_CHECKING:
    from cogniverse_core.events import EventQueue

logger = logging.getLogger(__name__)

_RLM_CACHE_LOCK = threading.Lock()


class RLMAwareMixin(ConfigManagerAware):
    """
    Mixin providing RLM inference capabilities to agents.

    RLM is **query-configurable** via RLMOptions in the input schema.
    This enables A/B testing between RLM and standard inference.

    Usage in agent:
        class SearchAgent(RLMAwareMixin, A2AAgent[SearchInput, ...]):
            async def _process_impl(self, input: SearchInput):
                # Check if RLM should be used for this query
                context = self._build_context(results)

                if self.should_use_rlm_for_query(input.rlm, context):
                    result = self.process_with_rlm(
                        query=input.query,
                        context=context,
                        rlm_options=input.rlm,
                        tenant_id=input.tenant_id,
                    )
                    return self._build_output(result)
                else:
                    return await self._standard_processing(input)

    A/B Testing Example:
        # Group A: Standard inference (rlm=None)
        input_a = SearchInput(query="...", rlm=None)

        # Group B: RLM inference
        input_b = SearchInput(query="...", rlm=RLMOptions(enabled=True))

        # Compare telemetry metrics in Phoenix dashboard
    """

    @staticmethod
    def _require_rlm_tenant(tenant_id: str) -> str:
        if not tenant_id:
            raise ValueError(
                "RLM inference requires the request's tenant_id; a shared agent "
                "instance serves every tenant, so the caller passes it per call."
            )
        return tenant_id

    def get_rlm(
        self,
        llm_config: LLMEndpointConfig,
        *,
        tenant_id: str,
        max_iterations: int = 10,
        max_llm_calls: int = 30,
        timeout_seconds: int = 300,
        cache: bool = True,
        event_queue: Optional["EventQueue"] = None,
        task_id: Optional[str] = None,
    ) -> RLMInference:
        """Get or create an RLM inference instance for one request's tenant.

        Args:
            llm_config: LLM endpoint configuration
            tenant_id: The request's tenant; routes the endpoint and scopes events
            max_iterations: Maximum REPL iteration loops
            max_llm_calls: Maximum LLM sub-calls
            timeout_seconds: Timeout for RLM processing
            cache: Whether identical DSPy LM responses may be reused
            event_queue: Optional EventQueue for real-time progress events
            task_id: Task identifier for events

        Returns:
            RLMInference instance (with InstrumentedRLM if event_queue provided)
        """
        tenant_id = self._require_rlm_tenant(tenant_id)
        # Route the endpoint through the gateway for this tenant before
        # building the LM (task ``rlm_inference``). With routing disabled the
        # endpoint is returned unchanged — the direct-to-backend path.
        routed = route_rlm_endpoint(llm_config, self.config_manager, tenant_id)

        # Always create new instance when event_queue is provided
        # (event_queue/task_id may change per request)
        if event_queue:
            return RLMInference(
                llm_config=routed,
                max_iterations=max_iterations,
                max_llm_calls=max_llm_calls,
                timeout_seconds=timeout_seconds,
                cache=cache,
                event_queue=event_queue,
                task_id=task_id,
                tenant_id=tenant_id,
            )

        # The last instance is reused while the tenant, routed identity and
        # caps match.
        key = (
            tenant_id,
            routed.model,
            routed.api_base,
            tuple(sorted((routed.extra_headers or {}).items())),
            max_iterations,
            max_llm_calls,
            timeout_seconds,
            cache,
        )
        # One build per key: the first caller builds under an in-flight
        # future that concurrent callers for the same key wait on. A failed
        # build reaches every waiter and is not cached.
        with _RLM_CACHE_LOCK:
            cached = self.__dict__.get("_rlm_cached")
            if cached is not None and cached[0] == key:
                return cached[1]
            inflight = self.__dict__.setdefault("_rlm_inflight", {})
            pending = inflight.get(key)
            if pending is None:
                pending = inflight[key] = Future()
                builder = True
            else:
                builder = False
        if not builder:
            return pending.result()

        try:
            instance = RLMInference(
                llm_config=routed,
                max_iterations=max_iterations,
                max_llm_calls=max_llm_calls,
                timeout_seconds=timeout_seconds,
                cache=cache,
                tenant_id=tenant_id,
            )
        except BaseException as exc:
            with _RLM_CACHE_LOCK:
                del inflight[key]
            pending.set_exception(exc)
            raise
        with _RLM_CACHE_LOCK:
            self.__dict__["_rlm_cached"] = (key, instance)
            del inflight[key]
        pending.set_result(instance)
        return instance

    def should_use_rlm_for_query(
        self,
        rlm_options: Optional[RLMOptions],
        context: str,
    ) -> bool:
        """
        Determine if RLM should be used based on query config and context.

        Args:
            rlm_options: RLMOptions from query input (None = disabled)
            context: The context string that would be processed

        Returns:
            True if RLM should be used for this query
        """
        if rlm_options is None:
            return False

        return rlm_options.should_use_rlm(len(context))

    def process_with_rlm(
        self,
        query: str,
        context: str,
        rlm_options: RLMOptions,
        system_prompt: Optional[str] = None,
        *,
        tenant_id: str,
        event_queue: Optional["EventQueue"] = None,
        task_id: Optional[str] = None,
    ) -> RLMResult:
        """
        Process query using RLM with the specified options.

        Args:
            query: User query
            context: Large context to process
            rlm_options: RLM configuration from query
            system_prompt: Optional system instructions
            tenant_id: The request's tenant (required)
            event_queue: Optional EventQueue for real-time progress events
            task_id: Task identifier for events

        Returns:
            RLMResult with answer and telemetry data
        """
        rlm_llm_config = rlm_endpoint(
            rlm_options,
            config_manager=self.config_manager,
            tenant_id=self._require_rlm_tenant(tenant_id),
        )

        rlm = self.get_rlm(
            llm_config=rlm_llm_config,
            max_iterations=rlm_options.max_iterations,
            max_llm_calls=rlm_options.max_llm_calls,
            timeout_seconds=rlm_options.timeout_seconds,
            cache=rlm_options.cache,
            event_queue=event_queue,
            task_id=task_id,
            tenant_id=tenant_id,
        )

        logger.info(
            f"Using RLM inference (max_iterations={rlm_options.max_iterations}, "
            f"max_llm_calls={rlm_options.max_llm_calls}, "
            f"timeout={rlm_options.timeout_seconds}s, context={len(context)} chars, "
            f"events={'enabled' if event_queue else 'disabled'})"
        )

        return rlm.process(
            query=query,
            context=context,
            system_prompt=system_prompt,
            include_trajectory=rlm_options.include_trajectory,
            trajectory_max_entries=rlm_options.trajectory_max_entries,
        )

    def get_rlm_telemetry(
        self,
        rlm_result: Optional[RLMResult],
        context_size: int,
    ) -> Dict[str, Any]:
        """
        Build telemetry dict for A/B testing comparison.

        Args:
            rlm_result: Result from RLM (None if RLM not used)
            context_size: Size of context in characters

        Returns:
            Dict with telemetry metrics for tracking
        """
        if rlm_result:
            return {
                **rlm_result.to_telemetry_dict(),
                "context_size_chars": context_size,
            }
        else:
            return {
                "rlm_enabled": False,
                "context_size_chars": context_size,
            }
