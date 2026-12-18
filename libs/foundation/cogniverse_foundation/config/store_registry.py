"""Config store plugins discovered through the ``cogniverse.config.stores``
entry-point group.

A backend package registers its ``ConfigStore`` implementation under its
backend type; ``create_default_config_manager`` builds the one the bootstrap
config names.
"""

from cogniverse_foundation.registry.entry_point_registry import EntryPointRegistry
from cogniverse_sdk.interfaces.config_store import ConfigStore


class ConfigStoreRegistry(EntryPointRegistry[ConfigStore]):
    """Registry of config store classes keyed by backend type."""

    _entry_point_group = "cogniverse.config.stores"
    _label = "config store"
