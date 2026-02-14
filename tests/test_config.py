"""Tests for configuration loading."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config import load_config, DEFAULT_CONFIG_PATH


def test_load_default_config():
    """Default config loads without errors and has expected keys."""
    config = load_config()
    assert "quant_type" in config
    assert config["quant_type"] == "Q4_K_M"
    assert "threads" in config
    assert "validate" in config


def test_load_user_config_override():
    """User config overrides default values."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump({"quant_type": "Q5_K_M", "threads": 4}, f)
        user_path = f.name

    try:
        config = load_config(user_path)
        assert config["quant_type"] == "Q5_K_M"
        assert config["threads"] == 4
    finally:
        os.unlink(user_path)


def test_missing_config_raises():
    """Missing user config raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/config.yaml")


def test_env_override(monkeypatch):
    """Environment variables override config values."""
    monkeypatch.setenv("QUANT_QUANT_TYPE", "Q8_0")
    monkeypatch.setenv("QUANT_THREADS", "16")
    monkeypatch.setenv("QUANT_VALIDATE", "true")

    config = load_config()
    assert config["quant_type"] == "Q8_0"
    assert config["threads"] == 16
    assert config["validate"] is True
