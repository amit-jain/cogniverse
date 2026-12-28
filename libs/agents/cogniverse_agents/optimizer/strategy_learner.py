"""
Strategy Learner — distills execution traces into reusable agent strategies.

Two distillation paths:
1. Pattern extraction: statistical analysis of which profiles/strategies/parameters
   scored best for different query types. No LLM needed.
2. LLM distillation: contrastive analysis of high-scoring vs low-scoring trace pairs
   to identify workflow-level insights. Uses DSPy.

Strategies are stored in Vespa memory via Mem0MemoryManager with type=strategy
metadata, enabling runtime retrieval by agents via MemoryAwareMixin.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from cogniverse_core.memory.manager import held_against_eviction
from cogniverse_evaluation.evaluators.agent_evaluators import serving_agent

logger = logging.getLogger(__name__)

STRATEGY_AGENT_NAME = "_strategy_store"
MIN_TRACES_FOR_PATTERN = 5
DEDUP_SIMILARITY_THRESHOLD = 0.9


def strategy_namespace(agent_name: str) -> str:
    """The Mem0 namespace holding one agent's strategies."""
    return f"{STRATEGY_AGENT_NAME}_{agent_name}"


def tenant_strategy_namespaces(config_manager, tenant_id: str) -> List[str]:
    """Strategy namespaces of every agent the tenant has an agent config for.

    Raises when the agent configs cannot be read.
    """
    return [
        strategy_namespace(name) for name in config_manager.list_agent_names(tenant_id)
    ]


@dataclass
class Strategy:
    """A learned strategy distilled from execution traces."""

    text: str
    applies_when: str
    agent: str
    level: str  # "org" | "user"
    confidence: float
    source: str  # "pattern_extraction" | "llm_distillation"
    tenant_id: str
    trace_count: int
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    # confirmation_count starts at 1 (every strategy is its own first
    # confirmation). On dedup, _store_strategy bumps this on the existing
    # record by delete-and-readd. Retrieval downweights low-confirmation
    # old strategies; the schema-driven cleanup hook retires
    # strategies with confirmation_count < 3 AND age > 30d.
    confirmation_count: int = 1
    last_confirmed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_memory_content(self) -> str:
        """Format as a clear preference statement for Mem0 LLM extraction.

        Mem0's LLM extracts memories from conversational content.
        Framing strategies as user preferences ensures they get stored.
        """
        return (
            f"I prefer the following approach for {self.agent}: {self.text} "
            f"I use this when {self.applies_when}."
        )

    def to_metadata(self) -> Dict[str, Any]:
        """Metadata tags for filtering during retrieval."""
        return {
            "type": "strategy",
            "kind": "learned_strategy",  # schema-driven lifecycle key
            "level": self.level,
            "agent": self.agent,
            "confidence": self.confidence,
            "source": self.source,
            "trace_count": self.trace_count,
            "applies_when": self.applies_when,
            "created_at": self.created_at,
            "confirmation_count": self.confirmation_count,
            "last_confirmed_at": self.last_confirmed_at,
        }


class StrategyStoreError(RuntimeError):
    """A pass could not store its strategies."""


@dataclass
class _StrategyWrite:
    """A strategy record a pass added, and the stored record it replaced."""

    memory_id: str
    tenant_id: str
    namespace: str
    replaced: Optional[Dict[str, Any]] = None


def _metadata_of(memory: Dict[str, Any]) -> Dict[str, Any]:
    """A stored memory's metadata as a dict; empty when it does not parse."""
    metadata = memory.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (ValueError, TypeError):
            return {}
    return metadata


class StrategyLearner:
    """Distills execution traces into reusable strategies.

    Input: Phoenix trigger dataset (scored trace examples from QualityMonitor).
    Output: Strategy objects stored in Vespa memory.
    """

    def __init__(
        self,
        memory_manager,
        tenant_id: str,
        org_id: Optional[str] = None,
        llm_config=None,
        config_manager=None,
    ):
        """
        Args:
            memory_manager: Mem0MemoryManager instance for strategy storage.
            tenant_id: User-level tenant ID for user strategies.
            org_id: Org-level ID for shared strategies. Extracted from tenant_id
                    if not provided (e.g., "acme:alice" → org_id="acme").
            llm_config: LLMEndpointConfig for LLM distillation. If None,
                        only pattern extraction runs.
            config_manager: ConfigManager whose agent configs name the
                        tenant's agents; required for a wildcard lookup.
        """
        self.memory_manager = memory_manager
        self.tenant_id = tenant_id
        self.llm_config = llm_config
        self.config_manager = config_manager

        if org_id:
            self.org_id = org_id
        elif ":" in tenant_id:
            from cogniverse_core.common.tenant_utils import parse_tenant_id

            self.org_id, _ = parse_tenant_id(tenant_id)
        else:
            self.org_id = tenant_id

    async def learn_from_trigger_dataset(
        self, trigger_df: pd.DataFrame
    ) -> List[Strategy]:
        """Run both distillation paths on a trigger dataset.

        Args:
            trigger_df: DataFrame from Phoenix trigger dataset with columns:
                agent, category (low_scoring/high_scoring), query, score, output

        Returns:
            List of distilled strategies (already stored in memory).
        """
        all_strategies = []

        # Path A: Pattern extraction (statistical, no LLM)
        pattern_strategies = self._extract_patterns(trigger_df)
        all_strategies.extend(pattern_strategies)
        logger.info(f"Pattern extraction produced {len(pattern_strategies)} strategies")

        # Path B: LLM distillation (contrastive, needs LLM)
        if self.llm_config:
            llm_strategies = await self._distill_with_llm(trigger_df)
            all_strategies.extend(llm_strategies)
            logger.info(f"LLM distillation produced {len(llm_strategies)} strategies")

        self._store_pass(all_strategies)
        return all_strategies

    def _store_pass(self, strategies: List[Strategy]) -> None:
        """Store every strategy of one pass, or none of them. The manager is
        held in its registry for the pass, so an eviction during it takes
        effect when the pass ends.

        Raises:
            StrategyStoreError: a store failed. The records the pass had
                stored are withdrawn; the error names any it could not.
        """
        written: List[_StrategyWrite] = []
        with held_against_eviction(self.memory_manager):
            for position, strategy in enumerate(strategies, start=1):
                try:
                    write = self._write_strategy(strategy)
                except Exception as exc:
                    kept = self._withdraw(written)
                    raise StrategyStoreError(
                        f"storing strategy {position} of {len(strategies)} for "
                        f"{strategy.agent} failed: {type(exc).__name__}: {exc}; "
                        + (
                            f"could not withdraw {len(kept)} of the "
                            f"{len(written)} stored before it: {kept}"
                            if kept
                            else f"withdrew the {len(written)} stored before it"
                        )
                    ) from exc
                if write is not None:
                    written.append(write)
        logger.info("Stored %d of %d strategies", len(written), len(strategies))

    def _withdraw(self, written: List["_StrategyWrite"]) -> List[str]:
        """Remove the records ``written`` added and restore those they
        replaced; returns the ids of the records still stored."""
        kept: List[str] = []
        for write in reversed(written):
            try:
                if write.replaced is not None:
                    self.memory_manager.add_memory(
                        content=write.replaced["memory"],
                        tenant_id=write.tenant_id,
                        agent_name=write.namespace,
                        metadata=_metadata_of(write.replaced),
                        infer=False,
                    )
                self.memory_manager.delete_memory(
                    memory_id=write.memory_id,
                    tenant_id=write.tenant_id,
                    agent_name=write.namespace,
                )
            except Exception as exc:
                logger.error(
                    "Could not withdraw strategy record %s under %s: %r",
                    write.memory_id,
                    write.namespace,
                    exc,
                )
                kept.append(write.memory_id)
        return kept

    def _extract_patterns(self, trigger_df: pd.DataFrame) -> List[Strategy]:
        """Path A: Extract statistical patterns from scored traces.

        Groups traces by agent and analyzes score distributions to identify
        what works and what doesn't for different query types.
        """
        strategies = []

        for agent_name in trigger_df["agent"].unique():
            agent_df = trigger_df[trigger_df["agent"] == agent_name]
            low = agent_df[agent_df["category"] == "low_scoring"]
            high = agent_df[agent_df["category"] == "high_scoring"]

            total = len(agent_df)
            if total < MIN_TRACES_FOR_PATTERN:
                continue

            # Strategy: overall quality assessment (non-numeric scores dropped)
            high_scores = pd.to_numeric(high["score"], errors="coerce").dropna()
            low_scores = pd.to_numeric(low["score"], errors="coerce").dropna()
            if len(high_scores) > 0 and len(low_scores) > 0:
                high_avg = high_scores.mean()
                low_avg = low_scores.mean()
                score_delta = high_avg - low_avg

                if score_delta > 0.3:
                    strategies.append(
                        self._pattern_strategy(
                            agent=agent_name,
                            text=(
                                f"High-scoring {agent_name} queries average "
                                f"{high_avg:.2f} while low-scoring average "
                                f"{low_avg:.2f}. Focus on improving queries "
                                f"similar to the low-scoring patterns."
                            ),
                            applies_when=f"Processing {agent_name} requests",
                            confidence=min(0.9, total / 50),
                            trace_count=total,
                        )
                    )

            # Strategy: identify query patterns in high vs low scoring
            high_queries = high["query"].tolist() if len(high) > 0 else []
            low_queries = low["query"].tolist() if len(low) > 0 else []

            keyword_strategies = self._extract_keyword_patterns(
                agent_name, high_queries, low_queries
            )
            strategies.extend(keyword_strategies)

            # Strategy: extract output patterns from high-scoring traces
            if len(high) >= MIN_TRACES_FOR_PATTERN:
                output_strategies = self._extract_output_patterns(agent_name, high)
                strategies.extend(output_strategies)

        return strategies

    def _extract_keyword_patterns(
        self,
        agent_name: str,
        high_queries: List[str],
        low_queries: List[str],
    ) -> List[Strategy]:
        """Identify keywords that correlate with high/low scores."""
        strategies = []

        keyword_categories = {
            "temporal": ["when", "before", "after", "during", "timeline", "sequence"],
            "object": ["what", "show", "find", "locate", "identify"],
            "action": ["how", "doing", "performing", "demonstrates"],
            "comparison": ["compare", "difference", "versus", "better", "similar"],
        }

        for category, keywords in keyword_categories.items():
            high_count = sum(
                1 for q in high_queries if any(kw in q.lower() for kw in keywords)
            )
            low_count = sum(
                1 for q in low_queries if any(kw in q.lower() for kw in keywords)
            )

            total = high_count + low_count
            if total < 3:
                continue

            high_ratio = high_count / total if total > 0 else 0

            if high_ratio > 0.7:
                strategies.append(
                    self._pattern_strategy(
                        agent=agent_name,
                        text=(
                            f"{category.title()} queries ({', '.join(keywords[:3])}) "
                            f"perform well with current {agent_name} configuration "
                            f"({high_ratio:.0%} score above threshold)."
                        ),
                        applies_when=f"Query contains {category} keywords",
                        confidence=min(0.85, total / 20),
                        trace_count=total,
                    )
                )
            elif high_ratio < 0.3 and total >= 5:
                strategies.append(
                    self._pattern_strategy(
                        agent=agent_name,
                        text=(
                            f"{category.title()} queries ({', '.join(keywords[:3])}) "
                            f"consistently score poorly ({high_ratio:.0%} above threshold). "
                            f"Consider alternative search strategy or profile for "
                            f"these query types."
                        ),
                        applies_when=f"Query contains {category} keywords",
                        confidence=min(0.85, total / 20),
                        trace_count=total,
                    )
                )

        return strategies

    def _extract_output_patterns(
        self, agent_name: str, high_df: pd.DataFrame
    ) -> List[Strategy]:
        """Extract patterns from high-scoring outputs (what worked)."""
        strategies = []

        if agent_name == "search":
            # Analyze result counts in high-scoring searches
            result_counts = []
            for _, row in high_df.iterrows():
                output = row.get("output", "{}")
                if isinstance(output, str):
                    try:
                        output = json.loads(output)
                    except Exception:
                        continue
                results = output.get("results", [])
                if isinstance(results, list):
                    result_counts.append(len(results))

            if result_counts and len(result_counts) >= MIN_TRACES_FOR_PATTERN:
                avg_count = sum(result_counts) / len(result_counts)
                strategies.append(
                    self._pattern_strategy(
                        agent=agent_name,
                        text=(
                            f"High-scoring searches return an average of "
                            f"{avg_count:.0f} results. Adjust top_k accordingly."
                        ),
                        applies_when="Configuring search result count",
                        confidence=0.7,
                        trace_count=len(result_counts),
                    )
                )

        return strategies

    async def _distill_with_llm(self, trigger_df: pd.DataFrame) -> List[Strategy]:
        """Path B: Contrastive LLM distillation from trace pairs.

        Pairs high-scoring and low-scoring traces for similar query types,
        feeds them to an LLM to identify what made the difference.
        """
        strategies = []

        for agent_name in trigger_df["agent"].unique():
            agent_df = trigger_df[trigger_df["agent"] == agent_name]
            low = agent_df[agent_df["category"] == "low_scoring"]
            high = agent_df[agent_df["category"] == "high_scoring"]

            if low.empty or high.empty:
                continue

            # Create contrastive pairs (up to 5 pairs per agent)
            pairs = []
            for _, low_row in low.head(5).iterrows():
                # Find the most similar high-scoring trace
                best_high = high.iloc[0] if len(high) > 0 else None
                if best_high is not None:
                    pairs.append((low_row, best_high))

            if not pairs:
                continue

            for low_trace, high_trace in pairs:
                strategy = await self._distill_single_pair(
                    agent_name, low_trace, high_trace
                )
                if strategy:
                    strategies.append(strategy)

        return strategies

    async def _distill_single_pair(
        self,
        agent_name: str,
        low_trace: pd.Series,
        high_trace: pd.Series,
    ) -> Optional[Strategy]:
        """Use LLM to analyze a single contrastive trace pair of scored agent
        type ``agent_name``; the strategy is held for the agent that serves
        it."""
        held_for = serving_agent(agent_name)
        try:
            import dspy

            from cogniverse_foundation.config.llm_factory import create_dspy_lm

            lm = create_dspy_lm(self.llm_config)

            class ContrastiveStrategyDistillation(dspy.Signature):
                """Analyze why one execution succeeded and another failed.
                Produce a concise, actionable strategy."""

                high_scoring_query = dspy.InputField(
                    desc="Query that produced good results"
                )
                high_scoring_output = dspy.InputField(
                    desc="Output from the successful execution"
                )
                high_score = dspy.InputField(desc="Quality score (0-1)")
                low_scoring_query = dspy.InputField(
                    desc="Query that produced poor results"
                )
                low_scoring_output = dspy.InputField(
                    desc="Output from the failed execution"
                )
                low_score = dspy.InputField(desc="Quality score (0-1)")
                agent_name = dspy.InputField(desc="Agent that processed both")

                strategy_text = dspy.OutputField(
                    desc="Concise actionable strategy (1-2 sentences)"
                )
                applies_when = dspy.OutputField(
                    desc="When this strategy should be applied (short condition)"
                )

            predictor = dspy.Predict(ContrastiveStrategyDistillation)

            high_output = high_trace.get("output", "{}")
            low_output = low_trace.get("output", "{}")
            if isinstance(high_output, str) and len(high_output) > 500:
                high_output = high_output[:500]
            if isinstance(low_output, str) and len(low_output) > 500:
                low_output = low_output[:500]

            with dspy.context(lm=lm):
                result = predictor(
                    high_scoring_query=str(high_trace.get("query", "")),
                    high_scoring_output=str(high_output),
                    high_score=str(high_trace.get("score", 0)),
                    low_scoring_query=str(low_trace.get("query", "")),
                    low_scoring_output=str(low_output),
                    low_score=str(low_trace.get("score", 0)),
                    agent_name=agent_name,
                )

            strategy_text = result.strategy_text
            applies_when = result.applies_when

            if not strategy_text or len(strategy_text) < 10:
                return None

            return Strategy(
                text=strategy_text,
                applies_when=applies_when,
                agent=held_for,
                level="org",
                confidence=0.6,
                source="llm_distillation",
                tenant_id=self.org_id,
                trace_count=2,
            )

        except Exception as e:
            logger.warning(f"LLM distillation failed for {agent_name}: {e}")
            return None

    def _pattern_strategy(
        self,
        agent: str,
        text: str,
        applies_when: str,
        confidence: float,
        trace_count: int,
    ) -> Strategy:
        """An org-level strategy from pattern extraction over the trigger
        rows of scored agent type ``agent``, held for the agent that serves
        it."""
        return Strategy(
            text=text,
            applies_when=applies_when,
            agent=serving_agent(agent),
            level="org",
            confidence=confidence,
            source="pattern_extraction",
            tenant_id=self.org_id,
            trace_count=trace_count,
        )

    def _store_strategy(self, strategy: Strategy) -> bool:
        """Store one strategy; False when the memory manager is not
        initialized."""
        return self._write_strategy(strategy) is not None

    def _write_strategy(self, strategy: Strategy) -> Optional["_StrategyWrite"]:
        """Store strategy in Vespa memory, bumping confirmation on dedup hits.

        A near-duplicate of a stored strategy replaces it with a copy whose
        ``confirmation_count`` is one higher and whose ``last_confirmed_at``
        is now: Mem0's ``update()`` changes content only, and a rediscovered
        strategy is a signal that keeps it alive against the schema-driven
        retirement hook. The copy is added before the record it replaces is
        deleted, so a failed store leaves the stored record in place.

        Returns the write, or ``None`` when the memory manager is not
        initialized.
        """
        if not self.memory_manager or not self.memory_manager.holds_store():
            logger.warning("Memory manager not initialized, skipping strategy storage")
            return None

        # Vespa's agent_id field isolates each agent's strategies at the
        # storage layer.
        agent_namespace = strategy_namespace(strategy.agent)

        # Deduplication read. An outage raises: a blind fresh write would
        # create a duplicate whose confirmation_count resets to 1.
        existing = self.memory_manager.get_all_memories(
            tenant_id=strategy.tenant_id,
            agent_name=agent_namespace,
        )

        record, replaced = strategy, None
        try:
            replaced = self._stored_duplicate(strategy, existing)
            if replaced is not None:
                record = self._confirmed_again(strategy, replaced)
        except Exception as e:
            logger.debug(f"Dedup match failed (non-fatal): {e}")
            record, replaced = strategy, None

        memory_id = self.memory_manager.add_memory(
            content=record.to_memory_content(),
            tenant_id=record.tenant_id,
            agent_name=agent_namespace,
            metadata=record.to_metadata(),
            infer=False,
        )
        if not memory_id:
            raise StrategyStoreError(
                f"the store returned no record for a {record.agent} strategy "
                f"under {agent_namespace}"
            )
        write = _StrategyWrite(
            memory_id=str(memory_id),
            tenant_id=record.tenant_id,
            namespace=agent_namespace,
            replaced=replaced,
        )
        if replaced is not None:
            try:
                self.memory_manager.delete_memory(
                    memory_id=replaced["id"],
                    tenant_id=record.tenant_id,
                    agent_name=agent_namespace,
                )
            except Exception:
                # The copy and the record it was to replace are both stored;
                # take the copy back so the confirmation is not counted twice.
                self.memory_manager.delete_memory(
                    memory_id=write.memory_id,
                    tenant_id=record.tenant_id,
                    agent_name=agent_namespace,
                )
                raise
            logger.info(
                "Bumped strategy confirmation_count for %s to %d ('%s...')",
                record.agent,
                record.confirmation_count,
                record.text[:60],
            )
        else:
            logger.info(
                f"Stored {record.level}-level {record.source} strategy "
                f"for {record.agent}: '{record.text[:60]}...'"
            )
        return write

    @staticmethod
    def _stored_duplicate(
        strategy: Strategy, existing: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """The stored strategy record ``strategy`` nearly repeats, if any."""
        for mem in existing:
            mem_text = mem.get("memory", "")
            if not mem_text or not mem.get("id"):
                continue
            if _metadata_of(mem).get("type") != "strategy":
                continue
            if (
                _text_overlap(strategy.to_memory_content(), mem_text)
                > DEDUP_SIMILARITY_THRESHOLD
            ):
                return mem
        return None

    @staticmethod
    def _confirmed_again(strategy: Strategy, stored: Dict[str, Any]) -> Strategy:
        """``strategy`` carrying the stored record's confirmations plus one."""
        stored_meta = _metadata_of(stored)
        return Strategy(
            text=strategy.text,
            applies_when=strategy.applies_when,
            agent=strategy.agent,
            level=strategy.level,
            confidence=max(
                strategy.confidence,
                float(stored_meta.get("confidence", 0.0) or 0.0),
            ),
            source=strategy.source,
            tenant_id=strategy.tenant_id,
            trace_count=strategy.trace_count
            + int(stored_meta.get("trace_count", 0) or 0),
            confirmation_count=int(stored_meta.get("confirmation_count", 1)) + 1,
        )

    def get_strategies_for_agent(
        self,
        query: str,
        agent_name: Optional[str],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant strategies for an agent and query.

        Two-level retrieval: user strategies + org strategies, from the
        agent's own namespace ``{STRATEGY_AGENT_NAME}_{agent_name}``.

        Args:
            query: Free-text query to find relevant strategies for.
            agent_name: The agent whose strategies to return. ``None`` or
                ``"*"`` searches the namespace of every agent the tenant has an
                agent config for and merges the results by score.
            top_k: Maximum strategies to return.

        Raises:
            ValueError: wildcard lookup without a ``config_manager``.
            Any read error from the agent configs or a namespace search.
        """
        if not self.memory_manager or not self.memory_manager.holds_store():
            return []

        if agent_name and agent_name != "*":
            namespaces = [strategy_namespace(agent_name)]
        else:
            if self.config_manager is None:
                raise ValueError(
                    "A wildcard strategy lookup reads the tenant's agent names "
                    "from its agent configs and needs a config_manager"
                )
            namespaces = tenant_strategy_namespaces(self.config_manager, self.tenant_id)

        all_strategies: List[Dict[str, Any]] = []
        for namespace in namespaces:
            all_strategies.extend(self._search_namespace(query, namespace, top_k))

        # Confirmation-aware decay: low-confirmation old strategies sink.
        ranked = self.rank_strategies_with_decay(all_strategies)
        return ranked[:top_k]

    def _search_namespace(
        self, query: str, namespace: str, top_k: int
    ) -> List[Dict[str, Any]]:
        """User-level then org-level hits from one strategy namespace."""
        levels = [("user", self.tenant_id)]
        if self.org_id != self.tenant_id:
            levels.append(("org", self.org_id))

        hits: List[Dict[str, Any]] = []
        for level, tenant_id in levels:
            for r in self.memory_manager.search_memory(
                query=f"strategy for {query}",
                tenant_id=tenant_id,
                agent_name=namespace,
                top_k=top_k,
            ):
                r["_level"] = level
                hits.append(r)
        return hits

    @staticmethod
    def rank_strategies_with_decay(
        strategies: List[Dict[str, Any]],
        *,
        now_iso: Optional[str] = None,
        low_confirmation_threshold: int = 3,
        downweight_age_days: int = 14,
        downweight_factor: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """re-rank strategies with confirmation-aware decay.

        Strategies with ``confirmation_count < threshold`` AND age greater
        than ``downweight_age_days`` are multiplied by ``downweight_factor``
        before re-sorting. Other strategies keep their original score (or
        confidence as a fallback when the search backend did not stamp one).

        Returns a new list sorted by adjusted score descending. Pure function
        — does not touch the backend or mutate the input dicts.
        """
        from datetime import datetime as _dt

        now = (
            _dt.fromisoformat(now_iso.replace("Z", "+00:00"))
            if now_iso
            else _dt.now(timezone.utc)
        )

        annotated: List[tuple] = []
        for s in strategies:
            meta = s.get("metadata") or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except (ValueError, TypeError):
                    meta = {}
            confirmations = int(meta.get("confirmation_count", 1) or 1)
            base_score = float(s.get("score", meta.get("confidence", 0.0)) or 0.0)

            created_at = meta.get("created_at")
            age_days = 0.0
            if created_at:
                try:
                    cdt = _dt.fromisoformat(str(created_at).replace("Z", "+00:00"))
                    if cdt.tzinfo is not None and now.tzinfo is None:
                        cdt = cdt.replace(tzinfo=None)
                    elif cdt.tzinfo is None and now.tzinfo is not None:
                        cdt = cdt.replace(tzinfo=now.tzinfo)
                    age_days = (now - cdt).total_seconds() / 86400.0
                except (ValueError, TypeError):
                    age_days = 0.0

            if (
                confirmations < low_confirmation_threshold
                and age_days > downweight_age_days
            ):
                adjusted = base_score * downweight_factor
            else:
                adjusted = base_score
            annotated.append((adjusted, s))

        annotated.sort(key=lambda pair: pair[0], reverse=True)
        return [s for _, s in annotated]

    @staticmethod
    def format_strategies_for_context(strategies: List[Dict[str, Any]]) -> str:
        """Format retrieved strategies for injection into agent context."""
        if not strategies:
            return ""

        lines = []
        for s in strategies:
            meta = s.get("metadata", {})
            text = s.get("memory", "")
            confidence = float(meta.get("confidence", 0))
            trace_count = int(meta.get("trace_count", 0))
            level = s.get("_level", meta.get("level", ""))

            line = f"- {text} (confidence: {confidence:.2f}"
            if trace_count:
                line += f", from {trace_count} traces"
            if level:
                line += f", {level}-level"
            line += ")"
            lines.append(line)

        return "## Learned Strategies\n" + "\n".join(lines)


def _text_overlap(a: str, b: str) -> float:
    """Simple word-level Jaccard similarity for deduplication."""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)
