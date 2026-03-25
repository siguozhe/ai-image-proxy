"""Tests for response normalizer module (RESP-01~04)"""
import time
import pytest

from ai_image_proxy.normalizer import (
    ResponseNormalizer,
    OpenAIError,
    make_error_response,
)
from ai_image_proxy.adapters.base import ImageGenerationResponse


class TestResponseFormat:
    """RESP-01: All responses follow OpenAI format specification"""

    def test_openai_images_response_format(self):
        """Test OpenAI images response format"""
        response = ImageGenerationResponse(
            created=int(time.time()),
            data=[{"b64_json": "fake_base64_data"}],
            model="wan2.6-t2i",
            provider="dashscope",
        )
        result = ResponseNormalizer.to_openai_images_response(response)

        assert "created" in result
        assert "data" in result
        assert isinstance(result["data"], list)
        assert len(result["data"]) == 1
        assert "b64_json" in result["data"][0]

    def test_openai_models_response_format(self):
        """Test OpenAI models response format"""
        models = {
            "dashscope-wan2.6-t2i": {
                "provider": "dashscope",
                "max_images": 4,
                "default_size": "1280*1280",
            }
        }
        result = ResponseNormalizer.to_openai_models_response(models)

        assert result["object"] == "list"
        assert "data" in result
        assert isinstance(result["data"], list)
        assert result["data"][0]["id"] == "dashscope-wan2.6-t2i"
        assert result["data"][0]["object"] == "model"
        assert result["data"][0]["owned_by"] == "dashscope"

    def test_response_includes_model_and_provider(self):
        """Test that model and provider are included in response"""
        response = ImageGenerationResponse(
            created=int(time.time()),
            data=[{"b64_json": "data"}],
            model="wan2.6-t2i",
            provider="dashscope",
        )
        result = ResponseNormalizer.to_openai_images_response(response)

        assert result["model"] == "wan2.6-t2i"
        assert result["provider"] == "dashscope"


class TestErrorFormat:
    """RESP-02: Error responses follow OpenAI error format"""

    def test_error_format_basic(self):
        """Test OpenAI error format"""
        result = ResponseNormalizer.to_openai_error(
            message="Test error",
            error_type=OpenAIError.INVALID_REQUEST,
            code="test_error",
        )

        assert "error" in result
        assert result["error"]["message"] == "Test error"
        assert result["error"]["type"] == "invalid_request_error"
        assert result["error"]["code"] == "test_error"

    def test_error_format_with_param(self):
        """Test error format with parameter"""
        result = ResponseNormalizer.to_openai_error(
            message="Invalid prompt",
            error_type=OpenAIError.INVALID_REQUEST,
            code="invalid_value",
            param="prompt",
        )

        assert result["error"]["param"] == "prompt"

    def test_make_error_response_helper(self):
        """Test make_error_response convenience function"""
        result = make_error_response(
            message="API error",
            error_type=OpenAIError.API_ERROR,
            code="provider_error",
        )

        assert result["error"]["message"] == "API error"
        assert result["error"]["type"] == "api_error"

    def test_all_error_types(self):
        """Test all OpenAI error types are defined"""
        assert OpenAIError.INVALID_REQUEST == "invalid_request_error"
        assert OpenAIError.AUTHENTICATION == "authentication_error"
        assert OpenAIError.PERMISSION == "permission_error"
        assert OpenAIError.NOT_FOUND == "not_found_error"
        assert OpenAIError.RATE_LIMIT == "rate_limit_error"
        assert OpenAIError.API_ERROR == "api_error"
        assert OpenAIError.SERVER_ERROR == "server_error"


class TestBase64Encoding:
    """RESP-03: Generated images are returned as Base64 data URLs"""

    def test_b64_json_in_response(self):
        """Test that b64_json is returned in response data"""
        response = ImageGenerationResponse(
            created=int(time.time()),
            data=[
                {"b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"},
                {"b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"},
            ],
            model="test-model",
            provider="test-provider",
        )
        result = ResponseNormalizer.to_openai_images_response(response)

        assert len(result["data"]) == 2
        for item in result["data"]:
            assert "b64_json" in item

    def test_url_format_supported(self):
        """Test that URL format is also supported"""
        response = ImageGenerationResponse(
            created=int(time.time()),
            data=[{"url": "https://example.com/image.png"}],
            model="test-model",
            provider="test-provider",
        )
        result = ResponseNormalizer.to_openai_images_response(response)

        assert "url" in result["data"][0]


class TestRevisedPrompt:
    """RESP-04: Response includes original prompt as revised_prompt field"""

    def test_revised_prompt_field(self):
        """Test revised_prompt field in response"""
        response = ImageGenerationResponse(
            created=int(time.time()),
            data=[{"b64_json": "data"}],
            model="wan2.6-t2i",
            provider="dashscope",
            revised_prompt="A beautiful sunset over mountains",
        )
        result = ResponseNormalizer.to_openai_images_response(response)

        assert "revised_prompt" in result
        assert result["revised_prompt"] == "A beautiful sunset over mountains"

    def test_revised_prompt_optional(self):
        """Test that revised_prompt is optional"""
        response = ImageGenerationResponse(
            created=int(time.time()),
            data=[{"b64_json": "data"}],
            model="test-model",
            provider="test-provider",
            revised_prompt=None,
        )
        result = ResponseNormalizer.to_openai_images_response(response)

        # revised_prompt should not be in result if None
        assert "revised_prompt" not in result

    def test_task_id_for_async(self):
        """Test task_id is included for async operations"""
        response = ImageGenerationResponse(
            created=int(time.time()),
            data=[],
            model="wan2.5-t2i-preview",
            provider="dashscope",
            task_id="task-abc123",
        )
        result = ResponseNormalizer.to_openai_images_response(response)

        assert result["task_id"] == "task-abc123"
