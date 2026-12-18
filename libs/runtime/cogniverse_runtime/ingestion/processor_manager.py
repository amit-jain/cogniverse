#!/usr/bin/env python3
"""Pluggable ProcessorManager with processor auto-discovery."""

import importlib
import logging
import pkgutil
from pathlib import Path
from typing import Any

from .processor_base import BaseProcessor, BaseStrategy


class ProcessorManager:
    """Plugin-based processor manager with auto-discovery."""

    def __init__(self, logger: logging.Logger, plugin_dir: Path | None = None):
        """
        Initialize processor manager with auto-discovery.

        Args:
            logger: Logger instance
            plugin_dir: Directory to search for processor plugins (defaults to processors/)
        """
        self.logger = logger
        self._processors: dict[str, BaseProcessor] = {}
        self._processor_classes: dict[str, type] = {}

        # Auto-discover processors
        if plugin_dir is None:
            plugin_dir = Path(__file__).parent / "processors"

        self._discover_processors(plugin_dir)
        self.logger.info(
            f"🔍 Discovered {len(self._processor_classes)} processor types"
        )

    def _discover_processors(self, plugin_dir: Path):
        """Auto-discover processor plugins by finding BaseProcessor subclasses."""
        if not plugin_dir.exists():
            self.logger.warning(f"Plugin directory not found: {plugin_dir}")
            return

        package_name = "cogniverse_runtime.ingestion.processors"

        for _importer, modname, ispkg in pkgutil.iter_modules([str(plugin_dir)]):
            if not ispkg:  # Skip packages, only load modules
                full_module_name = f"{package_name}.{modname}"
                try:
                    module = importlib.import_module(full_module_name)

                    # Look for BaseProcessor subclasses
                    for attr_name in dir(module):
                        attr = getattr(module, attr_name)
                        if (
                            isinstance(attr, type)
                            and issubclass(attr, BaseProcessor)
                            and attr != BaseProcessor
                            and hasattr(attr, "PROCESSOR_NAME")
                            and attr.PROCESSOR_NAME
                        ):
                            processor_name = attr.PROCESSOR_NAME
                            self._processor_classes[processor_name] = attr
                            self.logger.debug(
                                f"Discovered processor: {processor_name} from {modname}"
                            )

                except Exception as e:
                    self.logger.error(f"Failed to load module {full_module_name}: {e}")

    def initialize_from_strategies(
        self,
        strategy_set,
        service_urls: dict[str, str],
        generate_descriptions: bool = True,
    ):
        """Initialize processors dynamically from strategy set.

        ``service_urls`` is the ``{service_name: url}`` map of deployed
        inference services (from ``SystemConfig.inference_service_urls``).
        Any processor whose strategy declares ``inference_service`` has
        that key replaced with a concrete ``endpoint`` URL before the
        processor is constructed, and ``voice_detection_service`` with
        ``voice_endpoint``; the processor never sees a service name.
        Pass ``{}`` when no remote services are deployed — strategies that
        request one will then raise at init.

        When ``generate_descriptions`` is False the VLM processor is not
        constructed — the description strategy is skipped at execution time,
        so it needs neither the processor nor a ``vlm_endpoint``.
        """
        all_requirements = self._strategy_requirements(
            strategy_set, generate_descriptions
        )
        self.logger.info(f"🔧 Strategies require: {sorted(all_requirements)}")
        self._resolve_service_urls(all_requirements, service_urls)
        self._init_from_requirements(all_requirements)

    @staticmethod
    def _strategy_requirements(
        strategy_set, generate_descriptions: bool
    ) -> dict[str, dict[str, Any]]:
        """Processor configs the strategies ask for, without the description
        processors when descriptions are off."""
        requirements: dict[str, dict[str, Any]] = {}
        for strategy in strategy_set.get_all_strategies():
            if isinstance(strategy, BaseStrategy):
                requirements.update(strategy.get_required_processors())
        if not generate_descriptions:
            requirements.pop("vlm", None)
            requirements.pop("chunk_description", None)
        return requirements

    @classmethod
    def required_services(
        cls, strategy_set, generate_descriptions: bool = True
    ) -> frozenset[str]:
        """The inference services ``initialize_from_strategies`` resolves for
        a strategy set."""
        return frozenset(
            service
            for config in cls._strategy_requirements(
                strategy_set, generate_descriptions
            ).values()
            for service_key in cls._SERVICE_ENDPOINT_KEYS
            if (service := config.get(service_key))
        )

    def _resolve_service_urls(
        self,
        requirements: dict[str, dict[str, Any]],
        service_urls: dict[str, str],
    ) -> None:
        """Substitute each ``_SERVICE_ENDPOINT_KEYS`` service name with its URL.

        Processors stay env-agnostic and receive a literal URL. A profile
        that requests a service which is not deployed fails loud here so
        the mismatch surfaces at pipeline init, not at first ingest.
        """
        for processor_name, processor_config in requirements.items():
            for service_key, endpoint_key in self._SERVICE_ENDPOINT_KEYS.items():
                service_name = processor_config.pop(service_key, None)
                if not service_name:
                    continue
                url = service_urls.get(service_name)
                if not url:
                    available = sorted(service_urls)
                    raise ValueError(
                        f"Processor {processor_name!r} requests "
                        f"{service_key}={service_name!r} but no URL is "
                        f"configured. Deployed services: {available}."
                    )
                processor_config[endpoint_key] = url

    # The processor config key each service name is replaced under.
    _SERVICE_ENDPOINT_KEYS = {
        "inference_service": "endpoint",
        "voice_detection_service": "voice_endpoint",
    }

    # Processor types handled directly by ProcessingStrategySet._process_segmentation()
    # — they do not require a processor plugin, so skip them gracefully.
    # ``embedding`` is in this set because the live embedders
    # live in the ``embedding_generator/`` subpackage, which the discovery loop
    # below skips (it only loads top-level ``.py`` modules under ``processors/``).
    _STRATEGY_HANDLED_TYPES = frozenset(
        {
            "image",
            "audio_file",
            "document_file",
            "document_page",
            "code_file",
            "single_vector",
            "embedding",
        }
    )

    def _init_from_requirements(self, required_processors: dict[str, dict[str, Any]]):
        """Dynamically create processors from requirements."""
        for processor_name, processor_config in required_processors.items():
            if processor_name in self._processor_classes:
                processor_class = self._processor_classes[processor_name]
                self.logger.info(f"🔧 Creating {processor_name}")

                try:
                    # Add processor name to config for processors that need it
                    config_with_name = processor_config.copy()
                    config_with_name["processor_name"] = processor_name
                    processor = processor_class.from_config(
                        config_with_name, self.logger
                    )
                    self._processors[processor_name] = processor
                    self.logger.info(f"   ✅ {processor_name} initialized successfully")
                except Exception as e:
                    self.logger.error(f"   ❌ Failed to create {processor_name}: {e}")
                    raise
            elif processor_name in self._STRATEGY_HANDLED_TYPES:
                # These types are handled directly by ProcessingStrategySet without
                # needing a processor plugin — skip gracefully.
                self.logger.info(
                    f"   ⏭️ Skipping {processor_name} — handled by strategy directly"
                )
            else:
                raise ValueError(f"Unknown processor type: {processor_name}")

    def get_processor(self, name: str) -> BaseProcessor | None:
        """Get a processor by name."""
        return self._processors.get(name)

    def has_processor(self, name: str) -> bool:
        """Check if a processor is available."""
        return name in self._processors

    def list_processors(self) -> list[str]:
        """List all initialized processors."""
        return list(self._processors.keys())

    def list_available_processor_types(self) -> list[str]:
        """List all discoverable processor types."""
        return list(self._processor_classes.keys())

    def cleanup(self):
        """Cleanup all processors."""
        for processor in self._processors.values():
            if hasattr(processor, "cleanup"):
                try:
                    processor.cleanup()
                except Exception as e:
                    self.logger.error(
                        f"Error cleaning up {processor.get_processor_name()}: {e}"
                    )

        self._processors.clear()
