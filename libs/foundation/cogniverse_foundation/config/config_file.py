"""Where this process's config.json is."""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def discover_config_file() -> Path | None:
    """
    Auto-discover config.json from standard locations.

    Search order:
    1. COGNIVERSE_CONFIG env var (if set)
    2. configs/config.json (from current directory)
    3. ../configs/config.json (one level up)
    4. ../../configs/config.json (two levels up)

    Returns:
        Path to config.json if found, None otherwise
    """
    env_path = os.environ.get("COGNIVERSE_CONFIG")
    if env_path:
        path = Path(env_path)
        if path.exists():
            logger.debug("Found config via COGNIVERSE_CONFIG: %s", path)
            return path

    for path in (
        Path("configs/config.json"),
        Path("../configs/config.json"),
        Path("../../configs/config.json"),
    ):
        if path.exists():
            logger.debug("Found config at: %s", path.resolve())
            return path.resolve()

    return None
