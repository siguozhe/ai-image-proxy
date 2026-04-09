"""DashScope adapter for AI image generation.

Converts OpenAI-format requests to DashScope API format and responses back to OpenAI format.

Requirements covered:
- API-01: POST /v1/images/generations support for DashScope models
- API-02: POST /v1/chat/completions support for DashScope models
- API-05: GET /v1/tasks/{task_id} for async DashScope operations
- ROUT-01: dashscope-* prefix routing

DashScope API Reference:
- New API (wan2.6, qwen-image): https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation
- Old API (wan2.5, wan2.2): https://dashscope.aliyuncs.com/api/v1/services/aigc/text2image/image-synthesis
"""

import base64
import logging
import time
from typing import Any, Dict, List, Optional

import requests

from .base import BaseAdapter, ImageGenerationRequest, ImageGenerationResponse

logger = logging.getLogger(__name__)


class DashScopeAPIError(Exception):
    """Raised when DashScope API returns an error."""

    def __init__(
        self, message: str, code: str = "unknown", status_code: int = 500
    ):
        self.message = message
        self.code = code
        self.status_code = status_code
        super().__init__(message)


class DashScopeAdapter(BaseAdapter):
    """DashScope API adapter implementing BaseAdapter interface.

    Supports both synchronous and asynchronous image generation.
    - Sync models: qwen-image-2.0-pro, qwen-image, z-image-turbo, wan2.6-t2i
    - Async models: wan2.6-image, wan2.5-t2i-preview, wan2.2-t2i-flash
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize DashScope adapter with configuration.

        Args:
            config: Provider configuration from config.yaml
                - api_key: DashScope API key
                - base_url: DashScope API base URL
                - timeout: Request timeout in seconds
                - models: List of model configurations
        """
        self._config = config
        self._api_key = config.get("api_key", "")
        self._base_url = config.get(
            "base_url", "https://dashscope.aliyuncs.com"
        )
        self._timeout = config.get("timeout", 120)
        self._models: Dict[str, Dict[str, Any]] = {}

        # Build model configuration dict
        for model_config in config.get("models", []):
            model_name = model_config.get("name")
            if model_name:
                self._models[model_name] = model_config

        # API endpoints
        self._sync_url = (
            f"{self._base_url}/api/v1/services/aigc/multimodal-generation/generation"
        )
        self._async_url = (
            f"{self._base_url}/api/v1/services/aigc/image-generation/generation"
        )
        self._old_async_url = (
            f"{self._base_url}/api/v1/services/aigc/text2image/image-synthesis"
        )

        if not self._api_key:
            logger.warning("DashScope API key not configured")

    @property
    def provider_name(self) -> str:
        """Provider identifier."""
        return "dashscope"

    def get_supported_models(self) -> Dict[str, Dict[str, Any]]:
        """Return model configuration dictionary."""
        return self._models

    def _is_new_api_model(self, model_name: str) -> bool:
        """Check if model uses new API (generation endpoint)."""
        # New models: wan2.7-*, wan2.6-*, qwen-image*, z-image-turbo
        new_models = {
            "wan2.7-image-pro",
            "wan2.7-image",
            "wan2.6-t2i",
            "wan2.6-image",
            "qwen-image-2.0-pro",
            "qwen-image",
            "z-image-turbo",
        }
        return model_name in new_models

    def _is_sync_model(self, model_name: str) -> bool:
        """Check if model supports synchronous generation."""
        model_config = self._models.get(model_name, {})
        return model_config.get("sync", False)

    def _convert_size(self, size: str) -> str:
        """Convert OpenAI size format to DashScope format.

        OpenAI: 1024x1024 -> DashScope: 1024*1024
        """
        if not size:
            return "1280*1280"
        return size.replace("x", "*")

    def generate_image(
        self, request: ImageGenerationRequest
    ) -> ImageGenerationResponse:
        """Generate image(s) from prompt.

        Routes to sync or async method based on model capabilities.
        """
        model_config = self._models.get(request.model)
        if not model_config:
            raise DashScopeAPIError(
                f"Unknown model: {request.model}",
                code="model_not_found",
                status_code=400,
            )

        # Check if sync or async
        if self._is_sync_model(request.model):
            return self._generate_sync(request)
        else:
            return self._generate_async(request)

    def _generate_sync(
        self, request: ImageGenerationRequest
    ) -> ImageGenerationResponse:
        """Synchronous image generation using multimodal-generation API."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        # Build request payload for multimodal-generation API
        # New API uses messages format like chat
        size = self._convert_size(request.size)

        payload = {
            "model": request.model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"text": request.prompt}],
                    }
                ]
            },
            "parameters": {
                "size": size,
                "n": request.n,
            },
        }

        # Add negative prompt if provided (goes in parameters for new API)
        if request.negative_prompt:
            payload["parameters"]["negative_prompt"] = request.negative_prompt

        # Add seed if provided
        if request.seed:
            payload["parameters"]["seed"] = request.seed

        # Merge extra params
        if request.extra_params:
            payload["parameters"].update(request.extra_params)

        logger.info(
            f"DashScope sync request: model={request.model}, prompt={request.prompt[:50]}..."
        )

        try:
            response = requests.post(
                self._sync_url,
                headers=headers,
                json=payload,
                timeout=self._timeout,
            )

            if response.status_code != 200:
                error_data = response.json() if response.text else {}
                raise DashScopeAPIError(
                    error_data.get(
                        "message",
                        f"DashScope API error: {response.status_code}",
                    ),
                    code=error_data.get("code", "api_error"),
                    status_code=response.status_code,
                )

            result = response.json()

            # Check if async task was created
            output = result.get("output", {})
            if output.get("task_status") in ("PENDING", "RUNNING"):
                # Async task created, need to poll
                task_id = output.get("task_id")
                return ImageGenerationResponse(
                    created=int(time.time()),
                    data=[],
                    model=request.model,
                    provider=self.provider_name,
                    revised_prompt=request.prompt,
                    task_id=task_id,
                )

            # Sync response with images
            return self._parse_response(result, request)

        except requests.exceptions.Timeout:
            raise DashScopeAPIError(
                "DashScope API request timeout", code="timeout"
            )
        except requests.exceptions.RequestException as e:
            raise DashScopeAPIError(f"DashScope API request failed: {str(e)}")

    def _generate_async(
        self, request: ImageGenerationRequest
    ) -> ImageGenerationResponse:
        """Asynchronous image generation."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }

        size = self._convert_size(request.size)

        # Determine which API to use
        if self._is_new_api_model(request.model):
            url = self._async_url
            payload = {
                "model": request.model,
                "input": {"prompt": request.prompt},
                "parameters": {"size": size, "n": request.n},
            }
        else:
            # Old API format
            url = self._old_async_url
            payload = {
                "model": request.model,
                "input": {"prompt": request.prompt},
                "parameters": {
                    "style": "<auto>",
                    "size": size,
                    "n": request.n,
                },
            }

        logger.info(f"DashScope async request: model={request.model}")

        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=self._timeout,
            )

            if response.status_code not in (200, 201):
                error_data = response.json() if response.text else {}
                raise DashScopeAPIError(
                    error_data.get(
                        "message",
                        f"DashScope API error: {response.status_code}",
                    ),
                    code=error_data.get("code", "api_error"),
                    status_code=response.status_code,
                )

            result = response.json()
            task_id = result.get("output", {}).get("task_id")

            return ImageGenerationResponse(
                created=int(time.time()),
                data=[],
                model=request.model,
                provider=self.provider_name,
                revised_prompt=request.prompt,
                task_id=task_id,
            )

        except requests.exceptions.Timeout:
            raise DashScopeAPIError(
                "DashScope API request timeout", code="timeout"
            )
        except requests.exceptions.RequestException as e:
            raise DashScopeAPIError(f"DashScope API request failed: {str(e)}")

    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """Check async task status."""
        url = f"{self._base_url}/api/v1/tasks/{task_id}"

        headers = {
            "Authorization": f"Bearer {self._api_key}",
        }

        try:
            response = requests.get(url, headers=headers, timeout=30)

            if response.status_code == 404:
                return {"status": "not_found", "error": "Task not found"}

            if response.status_code != 200:
                return {
                    "status": "error",
                    "error": f"API error: {response.status_code}",
                }

            result = response.json()
            output = result.get("output", {})
            task_status = output.get("task_status", "UNKNOWN").lower()

            status_map = {
                "pending": "pending",
                "running": "running",
                "succeeded": "succeeded",
                "failed": "failed",
            }

            mapped_status = status_map.get(task_status, task_status)

            response_data = {
                "status": mapped_status,
                "task_id": task_id,
            }

            if mapped_status == "succeeded":
                # Extract and download images
                images = self._extract_images_from_result(result)
                if not images:
                    # Task succeeded but no images - likely download failure
                    logger.error(f"Task {task_id} succeeded but no images extracted - check network/DNS")
                    return {
                        "status": "error",
                        "error": "Image download failed - network or DNS issue",
                        "task_id": task_id,
                    }
                response_data["data"] = images

            if mapped_status == "failed":
                response_data["error"] = output.get("message", "Task failed")

            return response_data

        except requests.exceptions.RequestException as e:
            return {"status": "error", "error": str(e)}

    def _parse_response(
        self, result: Dict[str, Any], request: ImageGenerationRequest
    ) -> ImageGenerationResponse:
        """Parse DashScope API response into normalized format."""
        # Extract images from result
        images = self._extract_images_from_result(result)

        return ImageGenerationResponse(
            created=int(time.time()),
            data=images,
            model=request.model,
            provider=self.provider_name,
            revised_prompt=request.prompt,
        )

    def _extract_images_from_result(
        self, result: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """Extract and download images from DashScope response."""
        images = []
        output = result.get("output", {})

        # Check for new API format: output.choices[].message.content[]
        choices = output.get("choices", [])
        if choices:
            for choice in choices:
                message = choice.get("message", {})
                content = message.get("content", [])
                for item in content:
                    # New API format: {"type": "image", "image": "url"}
                    if item.get("type") == "image":
                        url = item.get("image")
                        if url:
                            b64_data = self._download_image_as_base64(url)
                            if b64_data:
                                images.append({"b64_json": b64_data})
                    # Also handle direct image field
                    elif item.get("image"):
                        url = item.get("image")
                        b64_data = self._download_image_as_base64(url)
                        if b64_data:
                            images.append({"b64_json": b64_data})
            return images

        # Old API format: output.results[].url
        results_list = output.get("results", [])
        for item in results_list:
            url = item.get("url")
            b64 = item.get("b64_json")

            if b64:
                images.append({"b64_json": b64})
            elif url:
                b64_data = self._download_image_as_base64(url)
                if b64_data:
                    images.append({"b64_json": b64_data})

        return images

    def _download_image_as_base64(
        self, url: str, timeout: int = 60
    ) -> Optional[str]:
        """Download image and convert to Base64 format.

        Reference: dashscope-proxy/app.py:248-287
        """
        try:
            logger.info(f"Downloading image: {url[:80]}...")

            response = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "AI-Image-Proxy/1.0"},
            )

            if response.status_code != 200:
                logger.error(
                    f"Image download failed: HTTP {response.status_code}"
                )
                return None

            image_data = response.content
            b64_data = base64.b64encode(image_data).decode("utf-8")

            logger.info(f"Image downloaded, size: {len(image_data) / 1024:.1f} KB")
            return b64_data

        except requests.exceptions.Timeout:
            logger.error("Image download timeout")
            return None
        except Exception as e:
            logger.error(f"Image download exception: {str(e)}")
            return None

    def supports_async(self) -> bool:
        """DashScope supports async operations."""
        return True
