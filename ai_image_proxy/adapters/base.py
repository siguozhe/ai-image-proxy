"""Abstract adapter interface for provider implementations.

Requirements covered:
- Provides contract for provider-specific implementations (per D-06 Adapter pattern)
- Enables ROUT-01~03 via consistent interface for routing

Usage:
    class DashScopeAdapter(BaseAdapter):
        def generate_image(self, request: ImageGenerationRequest) -> ImageGenerationResponse:
            # Provider-specific implementation
            pass
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ImageGenerationRequest:
    """Normalized request structure for image generation.

    This is the common format that all adapters receive, regardless of
    the underlying provider API format.
    """

    model: str
    """Model name (without provider prefix - stripped by router)."""

    prompt: str
    """Text description of the image to generate."""

    n: int = 1
    """Number of images to generate (1-4 typically)."""

    size: str = "1024x1024"
    """Image dimensions (e.g., '1024x1024', '1280*1280', '2K')."""

    response_format: str = "b64_json"
    """Response format: 'b64_json' or 'url'."""

    quality: Optional[str] = None
    """Image quality setting (provider-specific)."""

    style: Optional[str] = None
    """Image style setting (provider-specific)."""

    negative_prompt: Optional[str] = None
    """Negative prompt (DashScope-specific)."""

    seed: Optional[int] = None
    """Random seed for reproducibility."""

    extra_params: Dict[str, Any] = field(default_factory=dict)
    """Additional provider-specific parameters."""


@dataclass
class ImageGenerationResponse:
    """Normalized response structure for image generation.

    All adapters must return this format, which is then converted to
    OpenAI format by ResponseNormalizer.
    """

    created: int
    """Unix timestamp of image creation."""

    data: List[Dict[str, str]]
    """List of image data. Each item contains 'b64_json' or 'url'."""

    model: str
    """Model name used for generation."""

    provider: str
    """Provider name (e.g., 'dashscope', 'volcengine')."""

    revised_prompt: Optional[str] = None
    """Original prompt (for RESP-04)."""

    task_id: Optional[str] = None
    """Async task ID if generation is asynchronous."""


class BaseAdapter(ABC):
    """Abstract adapter interface for provider implementations.

    Each provider (DashScope, Volcengine) must implement this interface
    to provide consistent behavior for the routing layer.

    Per D-06: Use Adapter pattern for provider abstraction.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Provider identifier (e.g., 'dashscope', 'volcengine').

        This name is used in routing and error messages.
        """
        pass

    @abstractmethod
    def get_supported_models(self) -> Dict[str, Dict[str, Any]]:
        """Return model configuration dictionary.

        Returns:
            Dict mapping model names to their configurations.

        Example:
            {
                "wan2.6-t2i": {
                    "max_images": 4,
                    "default_size": "1280*1280",
                    "sync": True
                }
            }
        """
        pass

    @abstractmethod
    def generate_image(
        self, request: ImageGenerationRequest
    ) -> ImageGenerationResponse:
        """Generate image(s) from prompt.

        Args:
            request: Normalized generation request.

        Returns:
            Normalized generation response.

        Raises:
            ProviderAPIError: If the provider API call fails.
        """
        pass

    @abstractmethod
    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """Check async task status.

        Args:
            task_id: Provider-specific task identifier.

        Returns:
            Task status dict with at least 'status' and optionally 'data'.

        Example:
            {
                "status": "succeeded",  # pending, running, succeeded, failed
                "data": [{"b64_json": "..."}]  # if succeeded
            }
        """
        pass

    def supports_async(self) -> bool:
        """Whether provider supports async operations.

        Override in subclass if provider supports async image generation.
        """
        return False

    def supports_sync(self) -> bool:
        """Whether provider supports synchronous operations.

        Override in subclass if provider supports sync image generation.
        """
        return True

    def get_model_config(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get configuration for a specific model.

        Args:
            model_name: Model name (without provider prefix).

        Returns:
            Model configuration or None if not found.
        """
        return self.get_supported_models().get(model_name)

    def validate_request(self, request: ImageGenerationRequest) -> None:
        """Validate request parameters against model capabilities.

        Override in subclass for provider-specific validation.

        Args:
            request: Request to validate.

        Raises:
            ValueError: If request parameters are invalid.
        """
        model_config = self.get_model_config(request.model)
        if not model_config:
            raise ValueError(f"Unknown model: {request.model}")

        max_images = model_config.get("max_images", 1)
        if request.n < 1 or request.n > max_images:
            raise ValueError(
                f"n must be between 1 and {max_images} for model {request.model}"
            )
