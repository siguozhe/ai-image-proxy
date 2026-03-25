"""Response normalization to OpenAI format.

Requirements covered:
- RESP-01: All responses follow OpenAI format specification
- RESP-02: Error responses follow OpenAI error format
- RESP-03: Generated images are returned as Base64 data URLs
- RESP-04: Response includes original prompt as revised_prompt field
"""

import time
from typing import Any, Dict, List, Optional

from .adapters.base import ImageGenerationResponse


class OpenAIError:
    """OpenAI-compatible error types."""

    INVALID_REQUEST = "invalid_request_error"
    AUTHENTICATION = "authentication_error"
    PERMISSION = "permission_error"
    NOT_FOUND = "not_found_error"
    RATE_LIMIT = "rate_limit_error"
    API_ERROR = "api_error"
    SERVER_ERROR = "server_error"


class ResponseNormalizer:
    """Convert provider responses to OpenAI format.

    All responses from this service conform to the OpenAI API specification,
    ensuring compatibility with clients expecting OpenAI-format responses.

    Reference:
    - OpenAI Images API: https://platform.openai.com/docs/api-reference/images
    - OpenAI Models API: https://platform.openai.com/docs/api-reference/models
    """

    @staticmethod
    def to_openai_images_response(
        response: ImageGenerationResponse,
    ) -> Dict[str, Any]:
        """Normalize to OpenAI /v1/images/generations response format.

        OpenAI format:
        {
            "created": 1234567890,
            "data": [
                {"b64_json": "base64string"} or {"url": "https://..."}
            ]
        }

        Args:
            response: Normalized provider response.

        Returns:
            OpenAI-format response dict.
        """
        result = {
            "created": response.created,
            "data": response.data,
        }

        # Include model name (OpenAI extension, useful for debugging)
        if response.model:
            result["model"] = response.model

        # Include provider name (non-OpenAI, for transparency)
        if response.provider:
            result["provider"] = response.provider

        # RESP-04: Include revised_prompt field
        if response.revised_prompt:
            result["revised_prompt"] = response.revised_prompt

        # Include task_id for async operations
        if response.task_id:
            result["task_id"] = response.task_id

        return result

    @staticmethod
    def to_openai_models_response(
        models: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Normalize to OpenAI /v1/models response format.

        OpenAI format:
        {
            "object": "list",
            "data": [
                {"id": "model-name", "object": "model", "owned_by": "provider"}
            ]
        }

        Args:
            models: Dict of model name to model configuration.

        Returns:
            OpenAI-format models list response.
        """
        model_list = []
        for model_name, config in models.items():
            model_entry = {
                "id": model_name,
                "object": "model",
                "created": 1700000000,  # Placeholder timestamp
                "owned_by": config.get("provider", "unknown"),
            }

            # Include additional metadata
            if "alias" in config:
                model_entry["alias"] = config["alias"]
            if "max_images" in config:
                model_entry["max_images"] = config["max_images"]
            if "default_size" in config:
                model_entry["default_size"] = config["default_size"]

            model_list.append(model_entry)

        return {
            "object": "list",
            "data": model_list,
        }

    @staticmethod
    def to_openai_error(
        message: str,
        error_type: str = OpenAIError.SERVER_ERROR,
        code: str = "internal_error",
        param: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Normalize to OpenAI error response format.

        RESP-02: Error responses follow OpenAI error format.

        OpenAI format:
        {
            "error": {
                "message": "Error description",
                "type": "error_type",
                "code": "error_code",
                "param": "parameter_name"  # optional
            }
        }

        Args:
            message: Human-readable error message.
            error_type: Error type from OpenAIError constants.
            code: Specific error code.
            param: Parameter that caused the error (optional).

        Returns:
            OpenAI-format error response.
        """
        error = {
            "message": message,
            "type": error_type,
            "code": code,
        }

        if param:
            error["param"] = param

        return {"error": error}

    @staticmethod
    def to_openai_task_response(
        task_id: str,
        status: str,
        created: int,
        data: Optional[List[Dict[str, str]]] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create OpenAI-format async task status response.

        This is an extension for async image generation operations.

        Args:
            task_id: Task identifier.
            status: Task status (pending, running, succeeded, failed).
            created: Unix timestamp of task creation.
            data: Image data if succeeded.
            error: Error message if failed.

        Returns:
            Task status response.
        """
        response = {
            "id": task_id,
            "object": "task",
            "created": created,
            "status": status,
        }

        if status == "succeeded" and data:
            response["data"] = data

        if status == "failed" and error:
            response["error"] = error

        return response


def make_error_response(
    message: str,
    error_type: str = OpenAIError.SERVER_ERROR,
    code: str = "internal_error",
) -> Dict[str, Any]:
    """Convenience function for creating error responses.

    Args:
        message: Error message.
        error_type: Error type from OpenAIError.
        code: Error code.

    Returns:
        OpenAI-format error response.
    """
    return ResponseNormalizer.to_openai_error(message, error_type, code)
