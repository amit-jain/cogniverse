"""
Cogniverse Foundation Package.

Cross-cutting concerns and shared infrastructure used across all Cogniverse packages.

Modules:
- config: Configuration management (ConfigManager, unified config system)
- telemetry: Telemetry and observability (TelemetryManager, metrics)
- caching: Tenant-scoped caching infrastructure (TenantLRUCache)
- dspy: DSPy adapters and model-format helpers
- registry: Component registry primitives
"""

from importlib.metadata import version

from cogniverse_foundation.dspy_preload import load_dspy_dependencies

load_dspy_dependencies()

__version__ = version("cogniverse-foundation")
