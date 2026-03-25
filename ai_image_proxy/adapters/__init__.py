"""Provider adapters for AI image generation services."""

from .base import BaseAdapter, ImageGenerationRequest, ImageGenerationResponse
from .dashscope import DashScopeAdapter, DashScopeAPIError

__all__ = [
    "BaseAdapter",
    "ImageGenerationRequest",
    "ImageGenerationResponse",
    "DashScopeAdapter",
    "DashScopeAPIError",
]
