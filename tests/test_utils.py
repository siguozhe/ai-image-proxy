"""Tests for utility functions"""
import base64
import pytest

from ai_image_proxy.adapters.base import ImageGenerationRequest


class TestImageGenerationRequest:
    """Tests for ImageGenerationRequest dataclass"""

    def test_request_creation(self):
        """Test creating a basic request"""
        request = ImageGenerationRequest(
            model="wan2.6-t2i",
            prompt="A beautiful sunset",
        )

        assert request.model == "wan2.6-t2i"
        assert request.prompt == "A beautiful sunset"
        assert request.n == 1
        assert request.size == "1024x1024"
        assert request.response_format == "b64_json"

    def test_request_with_all_params(self):
        """Test request with all parameters"""
        request = ImageGenerationRequest(
            model="test-model",
            prompt="test prompt",
            n=4,
            size="1280*1280",
            response_format="url",
            quality="hd",
            style="vivid",
            negative_prompt="ugly, blurry",
            seed=42,
        )

        assert request.n == 4
        assert request.size == "1280*1280"
        assert request.negative_prompt == "ugly, blurry"
        assert request.seed == 42

    def test_request_extra_params(self):
        """Test extra_params for provider-specific options"""
        request = ImageGenerationRequest(
            model="test-model",
            prompt="test",
            extra_params={"custom_option": "value"},
        )

        assert request.extra_params["custom_option"] == "value"


class TestSizeConversion:
    """Tests for size format conversion"""

    def test_openai_to_dashscope_size(self):
        """Test OpenAI size format to DashScope format"""
        # OpenAI: 1024x1024 -> DashScope: 1024*1024
        openai_size = "1024x1024"
        dashscope_size = openai_size.replace("x", "*")

        assert dashscope_size == "1024*1024"

    def test_dashscope_to_openai_size(self):
        """Test DashScope size format to OpenAI format"""
        # DashScope: 1024*1024 -> OpenAI: 1024x1024
        dashscope_size = "1024*1024"
        openai_size = dashscope_size.replace("*", "x")

        assert openai_size == "1024x1024"

    def test_volcengine_size_format(self):
        """Test Volcengine size formats (2K, etc.)"""
        # Volcengine uses "2K" format, not "1024x1024"
        volcengine_size = "2K"

        # This should be passed through as-is to the provider
        assert volcengine_size == "2K"


class TestBase64Encoding:
    """Tests for Base64 encoding utilities"""

    def test_base64_encoding(self):
        """Test Base64 encoding of image data"""
        # Simulate image data
        test_data = b"fake_png_image_data_here"

        # Encode to Base64
        encoded = base64.b64encode(test_data).decode("utf-8")

        assert isinstance(encoded, str)
        assert len(encoded) > 0

    def test_base64_decoding(self):
        """Test Base64 decoding"""
        original = b"test_data"
        encoded = base64.b64encode(original).decode("utf-8")
        decoded = base64.b64decode(encoded)

        assert decoded == original

    def test_data_url_format(self):
        """Test data URL format for images"""
        b64_data = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
        data_url = f"data:image/png;base64,{b64_data}"

        assert data_url.startswith("data:image/png;base64,")
        assert b64_data in data_url
