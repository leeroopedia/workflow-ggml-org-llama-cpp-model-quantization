"""Configuration loading and merging for the quantization workflow."""

import os
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "default.yaml"


def load_config(config_path: str | None = None) -> dict[str, Any]:
    """Load configuration from YAML file with defaults.

    Loads the default configuration first, then overlays any user-provided
    config file on top. Environment variables prefixed with ``QUANT_`` override
    individual keys (e.g. ``QUANT_QUANT_TYPE=Q5_K_M``).

    Args:
        config_path: Optional path to a user YAML config file.

    Returns:
        Merged configuration dictionary.
    """
    with open(DEFAULT_CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    if config_path:
        user_path = Path(config_path)
        if not user_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(user_path, "r") as f:
            user_config = yaml.safe_load(f) or {}
        config.update({k: v for k, v in user_config.items() if v is not None})
        logger.info("Loaded user config from %s", config_path)

    # Environment variable overrides (QUANT_<KEY>=value)
    for key in config:
        env_key = f"QUANT_{key.upper()}"
        env_val = os.environ.get(env_key)
        if env_val is not None:
            # Coerce booleans
            if isinstance(config[key], bool):
                config[key] = env_val.lower() in ("true", "1", "yes")
            elif isinstance(config[key], int):
                config[key] = int(env_val)
            else:
                config[key] = env_val
            logger.debug("Override from env %s=%s", env_key, env_val)

    return config
