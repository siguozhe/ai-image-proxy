"""Tests for API endpoints (API-01~05)"""
import pytest
from unittest.mock import Mock, patch, MagicMock

from flask import Flask, jsonify, request
from flask_cors import CORS

from ai_image_proxy.adapters.base import ImageGenerationResponse
from ai_image_proxy.config import Config
from ai_image_proxy.registry import ProviderRegistry
from ai_image_proxy.normalizer import (
    ResponseNormalizer,
    OpenAIError,
    make_error_response,
)
from ai_image_proxy.adapters.base import ImageGenerationRequest
from ai_image_proxy.adapters.dashscope import DashScopeAdapter, DashScopeAPIError
from ai_image_proxy.adapters.volcengine import VolcengineAdapter, VolcengineAPIError


@pytest.fixture
def test_app():
    """Create test Flask app"""
    # Reset registry
    ProviderRegistry.reset_instance()
    registry = ProviderRegistry.get_instance()

    # Create fresh Flask app
    app = Flask(__name__)
    app.config["TESTING"] = True

    # Mock config
    mock_config = Mock()
    mock_config.server = {"host": "0.0.0.0", "port": 8080, "debug": False, "cors": True}
    mock_config.get_enabled_providers.return_value = {
        "dashscope": {
            "prefix": "dashscope-",
            "api_key": "test-key",
            "models": [{"name": "wan2.6-t2i", "max_images": 4}],
        },
        "volcengine": {
            "prefix": "volcengine-",
            "api_key": "test-key",
            "models": [{"name": "doubao-seedream-5", "max_images": 4}],
        },
    }

    # Register mock adapters
    for provider_name, provider_config in mock_config.get_enabled_providers().items():
        prefix = provider_config.get("prefix", f"{provider_name}-")
        if provider_name == "dashscope":
            adapter = DashScopeAdapter(provider_config)
            registry.register(adapter, prefix=prefix)
        elif provider_name == "volcengine":
            adapter = VolcengineAdapter(provider_config)
            registry.register(adapter, prefix=prefix)

    # Enable CORS
    CORS(app)

    # Store config and registry in app context
    app._config = mock_config
    app._registry = registry

    # Define routes
    @app.route("/health", methods=["GET"])
    def health_check():
        return jsonify({"status": "ok"})

    @app.route("/v1/models", methods=["GET"])
    def list_models():
        models = registry.get_all_models()
        return jsonify(ResponseNormalizer.to_openai_models_response(models))

    @app.route("/v1/images/generations", methods=["POST"])
    def images_generations():
        try:
            data = request.get_json(silent=True)
            if not data:
                return jsonify(make_error_response(
                    "Request body is required",
                    OpenAIError.INVALID_REQUEST,
                    "missing_body"
                )), 400

            model = data.get("model")
            if not model:
                return jsonify(make_error_response(
                    "model is required",
                    OpenAIError.INVALID_REQUEST,
                    "missing_model"
                )), 400

            prompt = data.get("prompt", "")

            adapter = registry.get_adapter(model)

            if not adapter:
                available_prefixes = ", ".join(registry.list_prefixes())
                return jsonify(make_error_response(
                    f"Unknown model: '{model}'. Available prefixes: {available_prefixes}",
                    OpenAIError.INVALID_REQUEST,
                    "model_not_found"
                )), 400

            original_model = registry.strip_prefix(model)

            gen_request = ImageGenerationRequest(
                model=original_model,
                prompt=prompt,
                n=data.get("n", 1),
                size=data.get("size", "1024x1024"),
                response_format=data.get("response_format", "b64_json"),
                quality=data.get("quality"),
                style=data.get("style"),
                negative_prompt=data.get("negative_prompt"),
                seed=data.get("seed"),
                extra_params=data.get("extra_params", {}),
            )

            response = adapter.generate_image(gen_request)
            return jsonify(ResponseNormalizer.to_openai_images_response(response))

        except (DashScopeAPIError, VolcengineAPIError) as e:
            return jsonify(make_error_response(
                str(e),
                OpenAIError.API_ERROR,
                e.code
            )), e.status_code

        except Exception as e:
            return jsonify(make_error_response(
                f"Internal server error: {str(e)}",
                OpenAIError.SERVER_ERROR
            )), 500

    @app.route("/v1/chat/completions", methods=["POST"])
    def chat_completions():
        try:
            data = request.get_json(silent=True)
            if not data:
                return jsonify(make_error_response(
                    "Request body is required",
                    OpenAIError.INVALID_REQUEST,
                    "missing_body"
                )), 400

            model = data.get("model")
            if not model:
                return jsonify(make_error_response(
                    "model is required",
                    OpenAIError.INVALID_REQUEST,
                    "missing_model"
                )), 400

            messages = data.get("messages", [])
            prompt = ""
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        prompt = content
                        break
                    elif isinstance(content, list):
                        for item in content:
                            if item.get("type") == "text":
                                prompt = item.get("text", "")
                                break
                        if prompt:
                            break

            if not prompt:
                return jsonify(make_error_response(
                    "No prompt found in messages",
                    OpenAIError.INVALID_REQUEST,
                    "missing_prompt"
                )), 400

            adapter = registry.get_adapter(model)

            if not adapter:
                available_prefixes = ", ".join(registry.list_prefixes())
                return jsonify(make_error_response(
                    f"Unknown model: '{model}'. Available prefixes: {available_prefixes}",
                    OpenAIError.INVALID_REQUEST,
                    "model_not_found"
                )), 400

            original_model = registry.strip_prefix(model)

            gen_request = ImageGenerationRequest(
                model=original_model,
                prompt=prompt,
                n=data.get("n", 1),
                size=data.get("size", "1024x1024"),
            )

            response = adapter.generate_image(gen_request)

            return jsonify({
                "id": f"chatcmpl-{response.created}",
                "object": "chat.completion",
                "created": response.created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"Generated {len(response.data)} image(s)",
                        "images": response.data,
                    },
                    "finish_reason": "stop",
                }],
                "provider": response.provider,
            })

        except (DashScopeAPIError, VolcengineAPIError) as e:
            return jsonify(make_error_response(
                str(e),
                OpenAIError.API_ERROR,
                e.code
            )), e.status_code

        except Exception as e:
            return jsonify(make_error_response(
                f"Internal server error: {str(e)}",
                OpenAIError.SERVER_ERROR
            )), 500

    @app.route("/v1/tasks/<task_id>", methods=["GET"])
    def task_status(task_id):
        try:
            found = False
            for provider_name in registry.list_providers():
                adapter = registry.get_provider(provider_name)
                if adapter and adapter.supports_async():
                    status = adapter.get_task_status(task_id)
                    task_status_val = status.get("status", "")

                    # Check if task was found (not "not_found" or "not_supported")
                    if task_status_val not in ("not_found", "not_supported"):
                        found = True
                        return jsonify(ResponseNormalizer.to_openai_task_response(
                            task_id=task_id,
                            status=task_status_val,
                            created=0,
                            data=status.get("data"),
                            error=status.get("error"),
                        ))

            if not found:
                return jsonify(make_error_response(
                    f"Task not found: {task_id}",
                    OpenAIError.NOT_FOUND,
                    "task_not_found"
                )), 404

        except Exception as e:
            return jsonify(make_error_response(
                f"Internal server error: {str(e)}",
                OpenAIError.SERVER_ERROR
            )), 500

    @app.errorhandler(404)
    def not_found(e):
        return jsonify(make_error_response(
            "Endpoint not found",
            OpenAIError.NOT_FOUND,
            "not_found"
        )), 404

    @app.errorhandler(500)
    def internal_error(e):
        return jsonify(make_error_response(
            "Internal server error",
            OpenAIError.SERVER_ERROR
        )), 500

    yield app

    # Cleanup
    ProviderRegistry.reset_instance()


@pytest.fixture
def client(test_app):
    """Create test client"""
    return test_app.test_client()


class TestHealthEndpoint:
    """API-04: User can check service health via GET /health"""

    def test_health_endpoint(self, client):
        """Test health check endpoint"""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "ok"


class TestListModels:
    """API-03: User can list available models via GET /v1/models"""

    def test_list_models_endpoint(self, client):
        """Test list models endpoint"""
        response = client.get("/v1/models")

        assert response.status_code == 200
        data = response.get_json()
        assert data["object"] == "list"
        assert "data" in data

    def test_models_include_providers(self, client):
        """Test that models include provider info"""
        response = client.get("/v1/models")
        data = response.get_json()

        # Should have models from both providers
        model_ids = [m["id"] for m in data["data"]]
        # Check that we have prefixed models
        has_dashscope = any("dashscope-" in mid for mid in model_ids)
        has_volcengine = any("volcengine-" in mid for mid in model_ids)

        assert has_dashscope or has_volcengine


class TestImagesGenerations:
    """API-01: User can generate images via POST /v1/images/generations"""

    def test_images_generations_missing_body(self, client):
        """Test error for missing request body"""
        response = client.post(
            "/v1/images/generations",
            data=None,
            content_type="application/json"
        )

        assert response.status_code == 400

    def test_images_generations_missing_model(self, client):
        """Test error for missing model"""
        response = client.post(
            "/v1/images/generations",
            json={"prompt": "test"}
        )

        assert response.status_code == 400
        data = response.get_json()
        assert "model" in data["error"]["message"].lower()

    def test_images_generations_unknown_model(self, client):
        """Test error for unknown model (ROUT-03)"""
        response = client.post(
            "/v1/images/generations",
            json={"model": "unknown-model", "prompt": "test"}
        )

        assert response.status_code == 400
        data = response.get_json()
        assert "Unknown model" in data["error"]["message"]

    @patch("ai_image_proxy.adapters.dashscope.DashScopeAdapter.generate_image")
    def test_images_generations_success(self, mock_generate, client):
        """Test successful image generation"""
        # Mock the generate_image method
        mock_generate.return_value = ImageGenerationResponse(
            created=1234567890,
            data=[{"b64_json": "fake_image_data"}],
            model="wan2.6-t2i",
            provider="dashscope",
        )

        response = client.post(
            "/v1/images/generations",
            json={
                "model": "dashscope-wan2.6-t2i",
                "prompt": "A beautiful sunset",
                "n": 1,
            }
        )

        assert response.status_code == 200
        data = response.get_json()
        assert "created" in data
        assert "data" in data
        assert len(data["data"]) == 1


class TestChatCompletions:
    """API-02: User can generate images via POST /v1/chat/completions"""

    def test_chat_completions_missing_body(self, client):
        """Test error for missing request body"""
        response = client.post(
            "/v1/chat/completions",
            data=None,
            content_type="application/json"
        )

        assert response.status_code == 400

    def test_chat_completions_missing_model(self, client):
        """Test error for missing model"""
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "test"}]}
        )

        assert response.status_code == 400

    def test_chat_completions_no_prompt(self, client):
        """Test error when no prompt in messages"""
        response = client.post(
            "/v1/chat/completions",
            json={"model": "dashscope-wan2.6-t2i", "messages": []}
        )

        assert response.status_code == 400
        data = response.get_json()
        assert "prompt" in data["error"]["message"].lower()

    @patch("ai_image_proxy.adapters.dashscope.DashScopeAdapter.generate_image")
    def test_chat_completions_success(self, mock_generate, client):
        """Test successful chat completion"""
        mock_generate.return_value = ImageGenerationResponse(
            created=1234567890,
            data=[{"b64_json": "fake_image_data"}],
            model="wan2.6-t2i",
            provider="dashscope",
        )

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "dashscope-wan2.6-t2i",
                "messages": [{"role": "user", "content": "Generate a sunset"}]
            }
        )

        assert response.status_code == 200
        data = response.get_json()
        assert data["object"] == "chat.completion"
        assert "choices" in data


class TestTaskStatus:
    """API-05: User can query async task status via GET /v1/tasks/{task_id}"""

    @patch("ai_image_proxy.adapters.dashscope.DashScopeAdapter.get_task_status")
    @patch("ai_image_proxy.adapters.dashscope.DashScopeAdapter.supports_async")
    def test_task_status_not_found(self, mock_supports_async, mock_get_status, client):
        """Test task not found"""
        mock_supports_async.return_value = True
        mock_get_status.return_value = {"status": "not_found"}

        response = client.get("/v1/tasks/nonexistent-task-id")

        assert response.status_code == 404
        data = response.get_json()
        assert "not found" in data["error"]["message"].lower()

    @patch("ai_image_proxy.adapters.dashscope.DashScopeAdapter.get_task_status")
    @patch("ai_image_proxy.adapters.dashscope.DashScopeAdapter.supports_async")
    def test_task_status_success(self, mock_supports_async, mock_get_status, client):
        """Test successful task status"""
        mock_supports_async.return_value = True
        mock_get_status.return_value = {
            "status": "succeeded",
            "data": [{"b64_json": "image_data"}],
        }

        response = client.get("/v1/tasks/task-123")

        assert response.status_code == 200
        data = response.get_json()
        assert data["status"] == "succeeded"
