"""AI Image Proxy - Unified API gateway for multiple image generation providers."""

__version__ = "1.0.0"

from .config import Config, ConfigError, load_config

__all__ = ["Config", "ConfigError", "load_config"]
