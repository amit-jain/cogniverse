"""
Pipeline Steps Package

Modular pipeline step implementations for video processing.
"""

from .embedding_generator import create_embedding_generator
from .vlm_descriptor import VLMDescriptor

__all__ = [
    "VLMDescriptor",
    "create_embedding_generator",
]
