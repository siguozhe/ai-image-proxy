"""Configuration management with YAML loading and environment variable support.

Requirements covered:
- CONF-01: User can configure API keys via config.yaml file
- CONF-02: User can override config values via environment variables
- CONF-03: Service fails fast with clear error if required config is missing
- CONF-04: Config file supports both DashScope and Volcengine provider settings
"""

import os
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Raised when configuration is invalid or missing"""
    pass


class Config:
    """Configuration manager with YAML loading and environment variable expansion.

    Usage:
        config = Config("config.yaml")
        api_key = config.get_provider_config("dashscope")["api_key"]
    """

    DEFAULT_CONFIG_PATH = "config.yaml"

    def __init__(self, config_path: Optional[str] = None):
        self._config_path = Path(config_path or self.DEFAULT_CONFIG_PATH)
        self._raw_config: Dict[str, Any] = {}
        self._config: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Load and process configuration file."""
        if not self._config_path.exists():
            raise ConfigError(
                f"Configuration file not found: {self._config_path}\n"
                "Please create config.yaml or specify a config path. "
                "See config.example.yaml for reference."
            )

        with open(self._config_path, "r", encoding="utf-8") as f:
            self._raw_config = yaml.safe_load(f) or {}

        self._config = self._expand_env_vars(self._raw_config)
        self._validate()

    def _expand_env_vars(self, value: Any) -> Any:
        """Recursively expand ${VAR} patterns to environment variables.

        Supports:
        - ${VAR} - replaced with os.getenv("VAR", "")
        - ${VAR:-default} - replaced with os.getenv("VAR", "default")
        """
        if isinstance(value, str):
            if value.startswith("${") and value.endswith("}"):
                inner = value[2:-1]

                # Handle default value: ${VAR:-default}
                if ":-" in inner:
                    var_name, default = inner.split(":-", 1)
                    return os.getenv(var_name, default)

                # Simple variable: ${VAR}
                return os.getenv(inner, "")

            return value

        elif isinstance(value, dict):
            return {k: self._expand_env_vars(v) for k, v in value.items()}

        elif isinstance(value, list):
            return [self._expand_env_vars(item) for item in value]

        return value

    def _validate(self) -> None:
        """Validate required configuration sections.

        Raises:
            ConfigError: If required configuration is missing or invalid.
        """
        if "server" not in self._config:
            raise ConfigError("Missing 'server' section in configuration")

        providers = self._config.get("providers", {})

        if not providers:
            raise ConfigError(
                "No providers configured. "
                "Add at least one provider to the 'providers' section."
            )

        # Validate each enabled provider has required fields
        for provider_name, provider_config in providers.items():
            if not provider_config.get("enabled", False):
                continue

            if not provider_config.get("api_key"):
                raise ConfigError(
                    f"Missing API key for provider '{provider_name}'. "
                    f"Set {provider_name.upper()}_API_KEY environment variable "
                    f"or add 'api_key' to config.yaml"
                )

            if not provider_config.get("base_url"):
                raise ConfigError(
                    f"Missing 'base_url' for provider '{provider_name}'"
                )

            logger.info(
                f"Provider '{provider_name}' configured with prefix '{provider_config.get('prefix', '')}'"
            )

    @property
    def server(self) -> Dict[str, Any]:
        """Get server configuration."""
        return self._config.get("server", {
            "host": "0.0.0.0",
            "port": 8080,
            "debug": False
        })

    @property
    def providers(self) -> Dict[str, Dict[str, Any]]:
        """Get all provider configurations."""
        return self._config.get("providers", {})

    def get_provider_config(self, provider_name: str) -> Optional[Dict[str, Any]]:
        """Get configuration for a specific provider."""
        return self._config.get("providers", {}).get(provider_name)

    def get_enabled_providers(self) -> Dict[str, Dict[str, Any]]:
        """Get all enabled provider configurations."""
        return {
            name: config
            for name, config in self.providers.items()
            if config.get("enabled", False)
        }

    def get_models(self) -> Dict[str, Dict[str, Any]]:
        """Get all models from all providers with prefixed names."""
        models = {}

        for provider_name, provider_config in self.get_enabled_providers().items():
            prefix = provider_config.get("prefix", f"{provider_name}-")

            for model_config in provider_config.get("models", []):
                model_name = model_config.get("name")
                if model_name:
                    prefixed_name = f"{prefix}{model_name}"
                    models[prefixed_name] = {
                        **model_config,
                        "provider": provider_name,
                        "original_name": model_name
                    }

        return models


def load_config(config_path: Optional[str] = None) -> Config:
    """Convenience function to load configuration.

    Args:
        config_path: Path to config file. Defaults to config.yaml.

    Returns:
        Config instance.

    Raises:
        ConfigError: If configuration is invalid.
    """
    return Config(config_path)
