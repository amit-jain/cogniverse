"""
Custom DSPy Modules for Synthetic Data Generation

Provides validated query generation modules that ensure output quality.
"""

import json
import logging
import re
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any

import dspy

from cogniverse_synthetic.dspy_signatures import (
    GenerateEntityQuery,
    RegenerateSyntheticExample,
    WriteRouterQueries,
)

logger = logging.getLogger(__name__)


class EntityQueryValidationError(ValueError):
    """No generated entity query passed validation within the retry budget."""


def topic_content_words(topic: str) -> list[str]:
    """The distinct words of ``topic`` longer than three characters, in order."""
    words: dict[str, str] = {}
    for word in re.findall(r"\w+", topic):
        if len(word) > 3:
            words.setdefault(word.casefold(), word)
    return list(words.values())


def _whole_span_pattern(text: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(text)}(?!\w)", flags=re.IGNORECASE)


def _strict_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


class ValidatedSyntheticExampleRegenerator(dspy.Module):
    """Generate strict schema-field updates from one human review decision."""

    def __init__(self, max_retries: int):
        super().__init__()
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 1
        ):
            raise ValueError("max_retries must be at least 1")
        self.max_retries = max_retries
        self.regenerate = dspy.ChainOfThought(RegenerateSyntheticExample)
        self.lm = None

    def forward(
        self,
        *,
        schema_name: str,
        source_context: Mapping[str, Any],
        reviewer_instruction: str,
        corrections: Mapping[str, Any],
        schema_contract: Mapping[str, Any],
    ) -> dspy.Prediction:
        if not isinstance(schema_name, str) or not schema_name.strip():
            raise ValueError("schema_name must be a non-empty string")
        if not isinstance(source_context, Mapping) or not source_context:
            raise ValueError("source_context must be a non-empty object")
        if (
            not isinstance(reviewer_instruction, str)
            or not reviewer_instruction.strip()
        ):
            raise ValueError("reviewer_instruction must be a non-empty string")
        if not isinstance(corrections, Mapping):
            raise ValueError("corrections must be an object")
        if not isinstance(schema_contract, Mapping) or not schema_contract:
            raise ValueError("schema_contract must be a non-empty object")

        inputs = {
            "schema_name": schema_name.strip(),
            "source_context_json": _strict_json(source_context),
            "reviewer_instruction": reviewer_instruction.strip(),
            "corrections_json": _strict_json(corrections),
            "schema_contract_json": _strict_json(schema_contract),
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                context = (
                    dspy.context(lm=self.lm) if self.lm is not None else nullcontext()
                )
                with context:
                    result = self.regenerate(**inputs)
                raw_updates = getattr(result, "updates_json", None)
                if not isinstance(raw_updates, str) or not raw_updates.strip():
                    raise ValueError("regenerator returned empty updates_json")
                updates = json.loads(raw_updates)
                if not isinstance(updates, dict) or not updates:
                    raise ValueError(
                        "regenerator updates_json must be a non-empty object"
                    )
                reasoning = getattr(result, "reasoning", None)
                if not isinstance(reasoning, str) or not reasoning.strip():
                    raise ValueError("regenerator returned empty reasoning")
                result.updates = updates
                result.reasoning = reasoning.strip()
                result._retry_count = attempt
                result._max_retries = self.max_retries
                return result
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc

        raise RuntimeError(
            "Synthetic example regeneration returned no strict JSON update after "
            f"{self.max_retries} attempts"
        ) from last_error


class ValidatedEntityQueryGenerator(dspy.Module):
    """
    Entity query generator that requires every complete entity and every topic
    content word in the query.

    The prompt names the required topic words, and each retry carries the
    rejected queries with what each left out.
    """

    def __init__(
        self,
        max_retries: int,
    ):
        super().__init__()
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        self.max_retries = max_retries
        self.generate = dspy.ChainOfThought(GenerateEntityQuery)
        self.lm = None

    def forward(
        self,
        topics: str,
        entities: Sequence[str],
        entity_types: Sequence[str],
    ) -> dspy.Prediction:
        """
        Generate entity-rich query with validation.

        Args:
            topics: Topic phrase from the source content
            entities: Ordered entity names
            entity_types: Entity types aligned one-to-one with ``entities``

        Returns:
            Prediction with validated query and generation metadata

        Raises:
            EntityQueryValidationError: If no generated query passes validation
        """
        if not isinstance(topics, str) or not topics.strip():
            raise ValueError("topics must be a non-empty string")
        if isinstance(entities, (str, bytes)) or not isinstance(entities, Sequence):
            raise TypeError("entities must be a sequence of strings")
        if isinstance(entity_types, (str, bytes)) or not isinstance(
            entity_types, Sequence
        ):
            raise TypeError("entity_types must be a sequence of strings")

        entity_list = list(entities)
        type_list = list(entity_types)
        if not entity_list:
            raise ValueError("entities must contain at least one item")
        if len(type_list) != len(entity_list):
            raise ValueError("entity_types must align one-to-one with entities")
        for index, entity in enumerate(entity_list):
            if not isinstance(entity, str) or not entity.strip():
                raise ValueError(f"entities[{index}] must be a non-empty string")
            if entity != entity.strip():
                raise ValueError(f"entities[{index}] must not contain outer whitespace")
        for index, entity_type in enumerate(type_list):
            if not isinstance(entity_type, str) or not entity_type.strip():
                raise ValueError(f"entity_types[{index}] must be a non-empty string")
            if entity_type != entity_type.strip():
                raise ValueError(
                    f"entity_types[{index}] must not contain outer whitespace"
                )

        topic_words = topic_content_words(topics)
        serialized_topic_words = json.dumps(topic_words, ensure_ascii=False)
        serialized_entities = json.dumps(entity_list, ensure_ascii=False)
        serialized_types = json.dumps(type_list, ensure_ascii=False)
        entity_patterns = [_whole_span_pattern(entity) for entity in entity_list]
        topic_word_patterns = [_whole_span_pattern(word) for word in topic_words]

        rejected_queries: list[dict[str, Any]] = []
        for attempt in range(self.max_retries):
            context = dspy.context(lm=self.lm) if self.lm is not None else nullcontext()
            with context:
                result = self.generate(
                    topics=topics,
                    topic_words=serialized_topic_words,
                    entities=serialized_entities,
                    entity_types=serialized_types,
                    rejected_queries=json.dumps(rejected_queries, ensure_ascii=False),
                )

            # DSPy returns None when the LM fails to produce the output field.
            query = result.query or ""
            missing_entities = [
                entity
                for entity, pattern in zip(entity_list, entity_patterns)
                if not pattern.search(query)
            ]
            missing_topic_words = [
                word
                for word, pattern in zip(topic_words, topic_word_patterns)
                if not pattern.search(query)
            ]
            if query and not missing_entities and not missing_topic_words:
                logger.debug(
                    "Generated valid query on attempt %d: %s", attempt + 1, query
                )
                result._retry_count = attempt
                result._max_retries = self.max_retries
                return result

            logger.debug(
                "Attempt %d/%d: query %r misses entities %s and topic words %s",
                attempt + 1,
                self.max_retries,
                query,
                missing_entities,
                missing_topic_words,
            )
            rejected_queries.append(
                {
                    "query": query,
                    "missing_entities": missing_entities,
                    "missing_topic_words": missing_topic_words,
                }
            )

        attempt_label = "attempt" if self.max_retries == 1 else "attempts"
        raise EntityQueryValidationError(
            "Entity query validation failed after "
            f"{self.max_retries} {attempt_label} for entities: "
            + ", ".join(entity_list)
            + "; topic words: "
            + ", ".join(topic_words)
            + "; rejected queries: "
            + json.dumps(rejected_queries, ensure_ascii=False)
        )


async def dspy_router_query_writer(medium: str, content: str) -> dict[str, str]:
    """Write one query per kind for an item with the LM of the active
    ``dspy.context``."""
    prediction = await dspy.Predict(WriteRouterQueries).acall(
        medium=medium, content=content
    )
    return {
        "question": prediction.question,
        "short_phrase": prediction.short_phrase,
        "request": prediction.request,
        "description": prediction.description,
    }
