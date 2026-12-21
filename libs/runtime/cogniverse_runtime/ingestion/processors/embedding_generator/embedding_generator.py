#!/usr/bin/env python3
"""
Generic Embedding Generator - Backend-agnostic implementation
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EmbeddingResult:
    """One embedding run. ``errors`` holds a ``{segment_id, error_type,
    error}`` record for every segment or document the run did not index;
    ``transient`` says another attempt can clear every one of them."""

    video_id: str
    total_documents: int
    documents_processed: int
    documents_fed: int
    processing_time: float
    errors: list[dict[str, str]]
    metadata: dict[str, Any]
    transient: bool = False


class BaseEmbeddingGenerator(ABC):
    def __init__(self, config: dict[str, Any], logger=None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    @abstractmethod
    def generate_embeddings(
        self, video_data: dict[str, Any], output_dir: Path
    ) -> EmbeddingResult:
        pass
