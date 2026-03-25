#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI Image Proxy - Unified API Gateway

A single service that provides OpenAI-compatible API access to multiple
AI image generation providers (DashScope, Volcengine).

Per D-08: Port 8080
"""

import logging
import sys
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from ai_image_proxy.config import Config, ConfigError
from ai_image_proxy.registry import ProviderRegistry
from ai_image_proxy.normalizer import (
    ResponseNormalizer,
    OpenAIError,
    make_error_response,
)
from ai_image_proxy.adapters.base import ImageGenerationRequest, ImageGenerationResponse
from ai_image_proxy.adapters.dashscope import DashScopeAdapter, DashScopeAPIError
from ai_image_proxy.adapters.volcengine import VolcengineAdapter, VolcengineAPIError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Create Flask app
app = Flask(__name__)

# Global config and registry
_config: Config = None
_registry: ProviderRegistry = None


def initialize_app(config_path: str = None) -> None:
    """Initialize the application with configuration.

    Args:
        config_path: Path to config file. Defaults to config.yaml.
    """
    global _config, _registry

    try:
        _config = Config(config_path)
    except ConfigError as e:
        logger.error(f"Configuration error: {e}")
        raise

    # Initialize registry
    _registry = ProviderRegistry.get_instance()
    _registry.reset_instance()
    _registry = ProviderRegistry.get_instance()

    # Register adapters for enabled providers
    for provider_name, provider_config in _config.get_enabled_providers().items():
        prefix = provider_config.get("prefix", f"{provider_name}-")

        if provider_name == "dashscope":
            adapter = DashScopeAdapter(provider_config)
            _registry.register(adapter, prefix=prefix)

        elif provider_name == "volcengine":
            adapter = VolcengineAdapter(provider_config)
            _registry.register(adapter, prefix=prefix)

        else:
            logger.warning(f"Unknown provider: {provider_name}")

    # Enable CORS if configured
    if _config.server.get("cors", True):
        CORS(app)

    logger.info(f"Initialized with providers: {_registry.list_providers()}")


def get_config() -> Config:
    """Get the application configuration."""
    return _config


def get_registry() -> ProviderRegistry:
    """Get the provider registry."""
    return _registry


# Auto-initialize on import (for Flask --app usage)
try:
    initialize_app()
except ConfigError as e:
    logger.warning(f"Could not initialize app on import: {e}")


# ============================================================================
# Helper Functions
# ============================================================================

def _poll_async_task(adapter, task_id: str, model: str, max_wait: int = 120, poll_interval: int = 2):
    """Poll async task until complete or timeout.

    Args:
        adapter: Provider adapter with get_task_status method
        task_id: Task identifier from async generation
        model: Model name for response
        max_wait: Maximum wait time in seconds (default 120)
        poll_interval: Polling interval in seconds (default 2)

    Returns:
        ImageGenerationResponse with image data

    Raises:
        DashScopeAPIError or VolcengineAPIError on failure
    """
    import time
    from .normalizer import OpenAIError

    start_time = time.time()

    while time.time() - start_time < max_wait:
        status = adapter.get_task_status(task_id)
        task_status = status.get("status", "unknown")

        logger.info(f"Task {task_id} status: {task_status}")

        if task_status == "succeeded":
            images = status.get("data", [])
            return ImageGenerationResponse(
                created=int(time.time()),
                data=images,
                model=model,
                provider=adapter.provider_name,
                revised_prompt="",
            )

        if task_status == "failed":
            error_msg = status.get("error", "Task failed")
            raise DashScopeAPIError(
                f"Async task failed: {error_msg}",
                code="task_failed",
                status_code=500,
            )

        if task_status == "not_found":
            raise DashScopeAPIError(
                f"Task not found: {task_id}",
                code="task_not_found",
                status_code=404,
            )

        # Wait before next poll
        time.sleep(poll_interval)

    # Timeout
    raise DashScopeAPIError(
        f"Async task timeout after {max_wait}s",
        code="timeout",
        status_code=504,
    )


# ============================================================================
# API Routes
# ============================================================================

@app.route("/health", methods=["GET"])
def health_check():
    """API-04: Health check endpoint.

    Returns:
        {"status": "ok"}
    """
    return jsonify({"status": "ok"})


@app.route("/v1/models", methods=["GET"])
def list_models():
    """API-03: List available models.

    Returns:
        OpenAI-format models list.
    """
    registry = get_registry()
    models = registry.get_all_models()

    return jsonify(ResponseNormalizer.to_openai_models_response(models))


@app.route("/v1/images/generations", methods=["POST"])
def images_generations():
    """API-01: Generate images.

    Request body:
        {
            "model": "dashscope-wan2.6-t2i",
            "prompt": "A beautiful sunset",
            "n": 1,
            "size": "1024x1024",
            "response_format": "b64_json"
        }

    Returns:
        OpenAI-format images response with Base64 data.
    """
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

        # Route to correct adapter via prefix
        registry = get_registry()
        adapter = registry.get_adapter(model)

        if not adapter:
            # ROUT-03: Clear error for unknown model
            available_prefixes = ", ".join(registry.list_prefixes())
            return jsonify(make_error_response(
                f"Unknown model: '{model}'. Available prefixes: {available_prefixes}",
                OpenAIError.INVALID_REQUEST,
                "model_not_found"
            )), 400

        # Strip prefix for provider-specific call
        original_model = registry.strip_prefix(model)

        # Build normalized request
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

        # Delegate to adapter
        response = adapter.generate_image(gen_request)

        # Handle async task - poll until complete
        if response.task_id and not response.data:
            logger.info(f"Async task created: {response.task_id}, polling for result...")
            response = _poll_async_task(adapter, response.task_id, response.model)

        return jsonify(ResponseNormalizer.to_openai_images_response(response))

    except (DashScopeAPIError, VolcengineAPIError) as e:
        logger.error(f"Provider API error: {e}")
        return jsonify(make_error_response(
            str(e),
            OpenAIError.API_ERROR,
            e.code
        )), e.status_code

    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        return jsonify(make_error_response(
            f"Internal server error: {str(e)}",
            OpenAIError.SERVER_ERROR
        )), 500


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    """API-02: Chat completions for image generation.

    This endpoint accepts chat-style requests and extracts the prompt
    from the messages to generate images.

    Request body:
        {
            "model": "dashscope-wan2.6-t2i",
            "messages": [{"role": "user", "content": "Generate an image of a cat"}]
        }

    Returns:
        OpenAI-format response with image data in content.
    """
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

        # Extract prompt from messages
        messages = data.get("messages", [])
        prompt = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    prompt = content
                    break
                elif isinstance(content, list):
                    # Multi-modal format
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

        # Route to correct adapter via prefix
        registry = get_registry()
        adapter = registry.get_adapter(model)

        if not adapter:
            available_prefixes = ", ".join(registry.list_prefixes())
            return jsonify(make_error_response(
                f"Unknown model: '{model}'. Available prefixes: {available_prefixes}",
                OpenAIError.INVALID_REQUEST,
                "model_not_found"
            )), 400

        # Strip prefix for provider-specific call
        original_model = registry.strip_prefix(model)

        # Get model config for default size (Volcengine needs larger images)
        model_config = adapter.get_supported_models().get(original_model, {})
        default_size = model_config.get("default_size", "1024x1024")

        # Build normalized request (use provided size or model default)
        gen_request = ImageGenerationRequest(
            model=original_model,
            prompt=prompt,
            n=data.get("n", 1),
            size=data.get("size") or default_size,
        )

        # Delegate to adapter
        response = adapter.generate_image(gen_request)

        # Handle async task - poll until complete
        if response.task_id and not response.data:
            logger.info(f"Async task created: {response.task_id}, polling for result...")
            response = _poll_async_task(adapter, response.task_id, response.model)

        # Convert images to image_url format for Zotero AI Butler compatibility
        images_in_url_format = []
        for img in response.data:
            b64_data = img.get("b64_json")
            if b64_data:
                images_in_url_format.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64_data}"
                    }
                })

        # Return as chat completion response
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
                    "images": images_in_url_format,
                },
                "finish_reason": "stop",
            }],
            "provider": response.provider,
        })

    except (DashScopeAPIError, VolcengineAPIError) as e:
        logger.error(f"Provider API error: {e}")
        return jsonify(make_error_response(
            str(e),
            OpenAIError.API_ERROR,
            e.code
        )), e.status_code

    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        return jsonify(make_error_response(
            f"Internal server error: {str(e)}",
            OpenAIError.SERVER_ERROR
        )), 500


@app.route("/v1/tasks/<task_id>", methods=["GET"])
def task_status(task_id):
    """API-05: Get async task status.

    Args:
        task_id: Task identifier from async image generation.

    Returns:
        Task status and image data if completed.
    """
    try:
        # Try to find which provider the task belongs to
        # We store task metadata with the provider name
        # For now, try all providers

        registry = get_registry()

        for provider_name in registry.list_providers():
            adapter = registry.get_provider(provider_name)
            if adapter and adapter.supports_async():
                status = adapter.get_task_status(task_id)

                if status.get("status") != "not_found":
                    return jsonify(ResponseNormalizer.to_openai_task_response(
                        task_id=task_id,
                        status=status.get("status"),
                        created=0,  # We don't have this info
                        data=status.get("data"),
                        error=status.get("error"),
                    ))

        return jsonify(make_error_response(
            f"Task not found: {task_id}",
            OpenAIError.NOT_FOUND,
            "task_not_found"
        )), 404

    except Exception as e:
        logger.exception(f"Task status error: {e}")
        return jsonify(make_error_response(
            f"Internal server error: {str(e)}",
            OpenAIError.SERVER_ERROR
        )), 500


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors."""
    return jsonify(make_error_response(
        "Endpoint not found",
        OpenAIError.NOT_FOUND,
        "not_found"
    )), 404


@app.errorhandler(500)
def internal_error(e):
    """Handle 500 errors."""
    return jsonify(make_error_response(
        "Internal server error",
        OpenAIError.SERVER_ERROR
    )), 500


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    try:
        initialize_app()
    except ConfigError as e:
        logger.error(f"Failed to initialize: {e}")
        sys.exit(1)

    config = get_config()
    server_config = config.server

    app.run(
        host=server_config.get("host", "0.0.0.0"),
        port=server_config.get("port", 8080),
        debug=server_config.get("debug", False),
    )
