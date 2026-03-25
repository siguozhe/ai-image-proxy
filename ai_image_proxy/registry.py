"""Provider registry for model prefix routing.

Requirements covered:
- ROUT-01: User can select DashScope models via dashscope-* prefix
- ROUT-02: User can select Volcengine models via volcengine-* prefix
- ROUT-03: Service returns clear error for unknown model names

Per D-07: Use Provider Registry for model prefix routing.
"""

import logging
from typing import Any, Dict, Optional

from .adapters.base import BaseAdapter

logger = logging.getLogger(__name__)


class ProviderRegistry:
    """Central registry for provider adapters with prefix-based routing.

    The registry maintains a mapping of model name prefixes to provider adapters.
    When a request comes in with a model like "dashscope-wan2.6-t2i", the
    registry routes it to the DashScope adapter.

    Usage:
        registry = ProviderRegistry.get_instance()
        registry.register(dashscope_adapter, prefix="dashscope-")
        registry.register(volcengine_adapter, prefix="volcengine-")

        adapter = registry.get_adapter("dashscope-wan2.6-t2i")
    """

    _instance: Optional["ProviderRegistry"] = None

    def __init__(self):
        """Initialize registry. Use get_instance() for singleton."""
        if ProviderRegistry._instance is not None:
            raise RuntimeError("ProviderRegistry is a singleton. Use get_instance().")

        self._providers: Dict[str, BaseAdapter] = {}
        self._prefixes: Dict[str, str] = {}  # prefix -> provider_name

    @classmethod
    def get_instance(cls) -> "ProviderRegistry":
        """Get the singleton registry instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance. For testing only."""
        cls._instance = None

    def register(self, adapter: BaseAdapter, prefix: str) -> None:
        """Register a provider adapter with routing prefix.

        Args:
            adapter: Provider adapter instance.
            prefix: Model name prefix for routing (e.g., "dashscope-").
        """
        provider_name = adapter.provider_name

        self._providers[provider_name] = adapter
        self._prefixes[prefix] = provider_name

        logger.info(f"Registered provider '{provider_name}' with prefix '{prefix}'")

    def unregister(self, provider_name: str) -> None:
        """Unregister a provider by name.

        Args:
            provider_name: Name of provider to unregister.
        """
        if provider_name in self._providers:
            del self._providers[provider_name]

            # Remove associated prefix
            prefix_to_remove = None
            for prefix, name in self._prefixes.items():
                if name == provider_name:
                    prefix_to_remove = prefix
                    break

            if prefix_to_remove:
                del self._prefixes[prefix_to_remove]

            logger.info(f"Unregistered provider '{provider_name}'")

    def get_adapter(self, model: str) -> Optional[BaseAdapter]:
        """Get adapter for a model by prefix matching.

        ROUT-01, ROUT-02: Route based on model prefix.

        Args:
            model: Model name with prefix (e.g., "dashscope-wan2.6-t2i").

        Returns:
            Adapter instance, or None if no matching prefix.
        """
        for prefix, provider_name in self._prefixes.items():
            if model.startswith(prefix):
                return self._providers.get(provider_name)

        return None

    def get_provider(self, provider_name: str) -> Optional[BaseAdapter]:
        """Get adapter by provider name.

        Args:
            provider_name: Provider name (e.g., "dashscope").

        Returns:
            Adapter instance, or None if not found.
        """
        return self._providers.get(provider_name)

    def get_all_models(self) -> Dict[str, Dict[str, Any]]:
        """Get all models from all providers with prefixed names.

        Returns:
            Dict mapping prefixed model names to their configurations.
        """
        models = {}

        for prefix, provider_name in self._prefixes.items():
            adapter = self._providers.get(provider_name)
            if not adapter:
                continue

            for model_name, config in adapter.get_supported_models().items():
                prefixed_name = f"{prefix}{model_name}"
                models[prefixed_name] = {
                    **config,
                    "provider": provider_name,
                    "original_name": model_name,
                }

        return models

    def get_prefix_for_model(self, model: str) -> Optional[str]:
        """Get the routing prefix for a model name.

        Args:
            model: Model name with prefix.

        Returns:
            Prefix string, or None if not found.
        """
        for prefix in self._prefixes:
            if model.startswith(prefix):
                return prefix

        return None

    def strip_prefix(self, model: str) -> str:
        """Strip the prefix from a model name.

        Args:
            model: Model name with prefix (e.g., "dashscope-wan2.6-t2i").

        Returns:
            Model name without prefix (e.g., "wan2.6-t2i").
        """
        prefix = self.get_prefix_for_model(model)
        if prefix:
            return model[len(prefix):]
        return model

    def list_providers(self) -> list:
        """List all registered provider names."""
        return list(self._providers.keys())

    def list_prefixes(self) -> list:
        """List all registered prefixes."""
        return list(self._prefixes.keys())


def get_registry() -> ProviderRegistry:
    """Convenience function to get the registry singleton."""
    return ProviderRegistry.get_instance()
