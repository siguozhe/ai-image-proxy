"""Volcengine Ark adapter for AI image generation.

Converts OpenAI-format requests to Volcengine Ark API format and responses back to OpenAI format.

Requirements covered:
- API-01: POST /v1/images/generations support for Volcengine models
- API-02: POST /v1/chat/completions support for Volcengine models
- ROUT-02: volcengine-* prefix routing

Volcengine Ark API Reference:
- Images API: https://ark.cn-beijing.volces.com/api/v3/images/generations
- Models: doubao-seedream-5-0-260128, doubao-seedream-4-5-251128, etc.
"""

import base64
import logging
import time
from typing import Any, Dict, List, Optional

import requests

from .base import BaseAdapter, ImageGenerationRequest, ImageGenerationResponse

logger = logging.getLogger(__name__)


class VolcengineAPIError(Exception):
    """Raised when Volcengine API returns an error."""

    def __init__(self, message: str, code: str = "unknown", status_code: int = 500):
        self.message = message
        self.code = code
        self.status_code = status_code
        super().__init__(message)


class VolcengineAdapter(BaseAdapter):
    """Volcengine Ark API adapter implementing BaseAdapter interface.

    Volcengine uses synchronous image generation through the Ark API.
    All models (Seedream series) support synchronous generation.
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize Volcengine adapter with configuration.

        Args:
            config: Provider configuration from config.yaml
                - api_key: Volcengine Ark API key (ARK_API_KEY)
                - base_url: Volcengine Ark API base URL
                - timeout: Request timeout in seconds
                - models: List of model configurations
        """
        self._config = config
        self._api_key = config.get("api_key", "")
        self._base_url = config.get(
            "base_url", "https://ark.cn-beijing.volces.com/api/v3"
        )
        self._timeout = config.get("timeout", 120)
        self._models: Dict[str, Dict[str, Any]] = {}

        # Build model configuration dict
        for model_config in config.get("models", []):
            model_name = model_config.get("name")
            if model_name:
                self._models[model_name] = model_config

        # Images API endpoint
        self._images_url = f"{self._base_url}/images/generations"

        if not self._api_key:
            logger.warning("Volcengine API key not configured")

    @property
    def provider_name(self) -> str:
        """Provider identifier."""
        return "volcengine"

    def get_supported_models(self) -> Dict[str, Dict[str, Any]]:
        """Return model configuration dictionary."""
        return self._models

    def generate_image(
        self, request: ImageGenerationRequest
    ) -> ImageGenerationResponse:
        """Generate image(s) from prompt.

        Volcengine uses synchronous generation only.

        Args:
            request: Normalized generation request.

        Returns:
            Normalized generation response with Base64 image data.
        """
        model_config = self._models.get(request.model)
        if not model_config:
            raise VolcengineAPIError(
                f"Unknown model: {request.model}",
                code="model_not_found",
                status_code=400,
            )

        return self._generate_sync(request)

    def _generate_sync(
        self, request: ImageGenerationRequest
    ) -> ImageGenerationResponse:
        """Synchronous image generation using Volcengine Ark API."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        # Get model config for default size
        model_config = self._models.get(request.model, {})
        default_size = model_config.get("default_size", "2K")

        # Use provided size or default (Volcengine uses "2K" or "1024x1024" format)
        size = request.size if request.size else default_size

        # Build request payload for Volcengine
        payload = {
            "model": request.model,
            "prompt": request.prompt,
            "size": size,
        }

        logger.info(f"Volcengine payload: {payload}")

        # Add optional parameters
        if request.n:
            payload["n"] = request.n

        if request.seed:
            payload["seed"] = request.seed

        # Add extra params for provider-specific options
        if request.extra_params:
            payload.update(request.extra_params)

        try:
            response = requests.post(
                self._images_url,
                headers=headers,
                json=payload,
                timeout=self._timeout,
            )

            if response.status_code != 200:
                error_data = response.json() if response.text else {}
                # Handle both nested error format and flat format
                error_msg = (
                    error_data.get("error", {}).get("message")
                    or error_data.get("message")
                    or f"Volcengine API error: {response.status_code}"
                )
                error_code = (
                    error_data.get("error", {}).get("code")
                    or error_data.get("code")
                    or "api_error"
                )
                raise VolcengineAPIError(
                    error_msg,
                    code=error_code,
                    status_code=response.status_code,
                )

            result = response.json()
            return self._parse_response(result, request)

        except requests.exceptions.Timeout:
            raise VolcengineAPIError(
                "Volcengine API request timeout", code="timeout"
            )
        except requests.exceptions.RequestException as e:
            raise VolcengineAPIError(f"Volcengine API request failed: {str(e)}")

    def _parse_response(
        self, result: Dict[str, Any], request: ImageGenerationRequest
    ) -> ImageGenerationResponse:
        """Parse Volcengine API response into normalized format."""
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
        """Extract and download images from Volcengine response.

        Volcengine returns images as URLs that need to be downloaded
        and converted to Base64.

        Reference: volcengine-proxy/app.py:147-180
        """
        images = []
        data_list = result.get("data", [])

        for item in data_list:
            # Check for URL or base64
            url = item.get("url")
            b64 = item.get("b64_json")

            if b64:
                # Already base64
                images.append({"b64_json": b64})
            elif url:
                # Download and convert to base64
                b64_data = self._download_image_as_base64(url)
                if b64_data:
                    images.append({"b64_json": b64_data})

        return images

    def _download_image_as_base64(
        self, url: str, timeout: int = 60
    ) -> Optional[str]:
        """Download image and convert to Base64 format.

        Args:
            url: Image URL to download.
            timeout: Download timeout in seconds.

        Returns:
            Base64 encoded string, or None on failure.
        """
        try:
            logger.info(f"Downloading image: {url}")

            response = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "AI-Image-Proxy/1.0"},
            )

            if response.status_code != 200:
                logger.error(f"Image download failed: HTTP {response.status_code}")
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

    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """Check async task status.

        Note: Volcengine uses synchronous generation, so this
        always returns "not_supported".

        Returns:
            Dict indicating async is not supported.
        """
        return {
            "status": "not_supported",
            "error": "Volcengine does not support async task status",
        }

    def supports_async(self) -> bool:
        """Volcengine uses synchronous generation only."""
        return False

    def supports_sync(self) -> bool:
        """Volcengine supports synchronous generation."""
        return True
