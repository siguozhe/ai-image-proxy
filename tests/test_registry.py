"""Tests for provider registry module (ROUT-01~03)"""
import pytest

from ai_image_proxy.registry import ProviderRegistry
from ai_image_proxy.adapters.base import BaseAdapter, ImageGenerationRequest, ImageGenerationResponse
from typing import Dict, Any


class MockAdapter(BaseAdapter):
    """Mock adapter for testing"""

    def __init__(self, name: str, models: Dict[str, Dict[str, Any]]):
        self._name = name
        self._models = models

    @property
    def provider_name(self) -> str:
        return self._name

    def get_supported_models(self) -> Dict[str, Dict[str, Any]]:
        return self._models

    def generate_image(self, request: ImageGenerationRequest) -> ImageGenerationResponse:
        return ImageGenerationResponse(
            created=0,
            data=[],
            model=request.model,
            provider=self._name,
        )

    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        return {"status": "not_supported"}


class TestProviderRegistry:
    """Tests for ProviderRegistry"""

    @pytest.fixture(autouse=True)
    def reset_registry(self):
        """Reset registry before each test"""
        ProviderRegistry.reset_instance()
        yield
        ProviderRegistry.reset_instance()

    @pytest.fixture
    def registry(self):
        """Get fresh registry instance"""
        return ProviderRegistry.get_instance()

    @pytest.fixture
    def dashscope_adapter(self):
        return MockAdapter("dashscope", {
            "wan2.6-t2i": {"max_images": 4},
            "qwen-image": {"max_images": 4},
        })

    @pytest.fixture
    def volcengine_adapter(self):
        return MockAdapter("volcengine", {
            "doubao-seedream-5-0-260128": {"max_images": 4},
        })


class TestDashScopePrefix(TestProviderRegistry):
    """ROUT-01: User can select DashScope models via dashscope-* prefix"""

    def test_dashscope_prefix_routing(self, registry, dashscope_adapter):
        """Test routing with dashscope- prefix"""
        registry.register(dashscope_adapter, prefix="dashscope-")

        adapter = registry.get_adapter("dashscope-wan2.6-t2i")

        assert adapter is not None
        assert adapter.provider_name == "dashscope"

    def test_dashscope_multiple_models(self, registry, dashscope_adapter):
        """Test routing for multiple dashscope models"""
        registry.register(dashscope_adapter, prefix="dashscope-")

        assert registry.get_adapter("dashscope-wan2.6-t2i").provider_name == "dashscope"
        assert registry.get_adapter("dashscope-qwen-image").provider_name == "dashscope"


class TestVolcenginePrefix(TestProviderRegistry):
    """ROUT-02: User can select Volcengine models via volcengine-* prefix"""

    def test_volcengine_prefix_routing(self, registry, volcengine_adapter):
        """Test routing with volcengine- prefix"""
        registry.register(volcengine_adapter, prefix="volcengine-")

        adapter = registry.get_adapter("volcengine-doubao-seedream-5-0-260128")

        assert adapter is not None
        assert adapter.provider_name == "volcengine"


class TestUnknownModel(TestProviderRegistry):
    """ROUT-03: Service returns clear error for unknown model names"""

    def test_unknown_model_returns_none(self, registry, dashscope_adapter, volcengine_adapter):
        """Test that unknown model prefix returns None"""
        registry.register(dashscope_adapter, prefix="dashscope-")
        registry.register(volcengine_adapter, prefix="volcengine-")

        adapter = registry.get_adapter("unknown-model-name")

        assert adapter is None

    def test_unknown_prefix_returns_none(self, registry):
        """Test that unknown prefix returns None"""
        adapter = registry.get_adapter("other-provider-model")

        assert adapter is None


class TestGetAllModels(TestProviderRegistry):
    """Tests for get_all_models"""

    def test_get_all_models(self, registry, dashscope_adapter, volcengine_adapter):
        """Test that all models are returned with prefixes"""
        registry.register(dashscope_adapter, prefix="dashscope-")
        registry.register(volcengine_adapter, prefix="volcengine-")

        models = registry.get_all_models()

        assert "dashscope-wan2.6-t2i" in models
        assert "dashscope-qwen-image" in models
        assert "volcengine-doubao-seedream-5-0-260128" in models

    def test_models_include_provider_info(self, registry, dashscope_adapter):
        """Test that models include provider info"""
        registry.register(dashscope_adapter, prefix="dashscope-")

        models = registry.get_all_models()

        assert models["dashscope-wan2.6-t2i"]["provider"] == "dashscope"
        assert models["dashscope-wan2.6-t2i"]["original_name"] == "wan2.6-t2i"


class TestStripPrefix(TestProviderRegistry):
    """Tests for strip_prefix"""

    def test_strip_prefix(self, registry, dashscope_adapter):
        """Test stripping prefix from model name"""
        registry.register(dashscope_adapter, prefix="dashscope-")

        assert registry.strip_prefix("dashscope-wan2.6-t2i") == "wan2.6-t2i"

    def test_strip_prefix_no_match(self, registry):
        """Test strip prefix when no prefix matches"""
        assert registry.strip_prefix("unknown-model") == "unknown-model"


class TestListProviders(TestProviderRegistry):
    """Tests for listing providers and prefixes"""

    def test_list_providers(self, registry, dashscope_adapter, volcengine_adapter):
        """Test listing all providers"""
        registry.register(dashscope_adapter, prefix="dashscope-")
        registry.register(volcengine_adapter, prefix="volcengine-")

        providers = registry.list_providers()

        assert "dashscope" in providers
        assert "volcengine" in providers

    def test_list_prefixes(self, registry, dashscope_adapter, volcengine_adapter):
        """Test listing all prefixes"""
        registry.register(dashscope_adapter, prefix="dashscope-")
        registry.register(volcengine_adapter, prefix="volcengine-")

        prefixes = registry.list_prefixes()

        assert "dashscope-" in prefixes
        assert "volcengine-" in prefixes
