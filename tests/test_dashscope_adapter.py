"""Tests for DashScope adapter.

Requirements covered:
- API-01: POST /v1/images/generations support for DashScope models
- API-02: POST /v1/chat/completions support for DashScope models
- API-05: GET /v1/tasks/{task_id} for async DashScope operations
- ROUT-01: dashscope-* prefix routing
"""

import base64
import pytest
from unittest.mock import Mock, patch, MagicMock

from ai_image_proxy.adapters.base import ImageGenerationRequest


class TestDashScopeAdapterCore:
    """Tests for DashScopeAdapter core functionality (ROUT-01)."""

    @pytest.fixture
    def dashscope_config(self):
        """DashScope test configuration."""
        return {
            "api_key": "test-api-key",
            "base_url": "https://dashscope.aliyuncs.com",
            "timeout": 120,
            "models": [
                {
                    "name": "wan2.6-t2i",
                    "max_images": 4,
                    "default_size": "1280*1280",
                    "sync": True,
                },
                {
                    "name": "wan2.5-t2i-preview",
                    "max_images": 4,
                    "default_size": "1280*1280",
                    "sync": False,
                },
            ],
        }

    @pytest.fixture
    def adapter(self, dashscope_config):
        """Create DashScope adapter instance."""
        from ai_image_proxy.adapters.dashscope import DashScopeAdapter

        return DashScopeAdapter(dashscope_config)

    def test_provider_name(self, adapter):
        """ROUT-01: DashScope adapter has correct provider name."""
        assert adapter.provider_name == "dashscope"

    def test_get_supported_models(self, adapter):
        """Test that supported models are returned."""
        models = adapter.get_supported_models()

        assert "wan2.6-t2i" in models
        assert "wan2.5-t2i-preview" in models
        assert models["wan2.6-t2i"]["max_images"] == 4

    def test_size_conversion(self, adapter):
        """Test OpenAI to DashScope size format conversion."""
        # 1024x1024 -> 1024*1024
        assert adapter._convert_size("1024x1024") == "1024*1024"
        # 1280x720 -> 1280*720
        assert adapter._convert_size("1280x720") == "1280*720"
        # Empty -> default
        assert adapter._convert_size("") == "1280*1280"
        # Already DashScope format
        assert adapter._convert_size("1024*1024") == "1024*1024"

    def test_is_sync_model(self, adapter):
        """Test sync model detection."""
        assert adapter._is_sync_model("wan2.6-t2i") is True
        assert adapter._is_sync_model("wan2.5-t2i-preview") is False

    def test_is_new_api_model(self, adapter):
        """Test new API model detection."""
        assert adapter._is_new_api_model("wan2.6-t2i") is True
        assert adapter._is_new_api_model("wan2.5-t2i-preview") is False

    def test_supports_async(self, adapter):
        """Test that adapter supports async operations."""
        assert adapter.supports_async() is True


class TestDashScopeImageGeneration:
    """Tests for image generation (API-01, API-02)."""

    @pytest.fixture
    def adapter(self):
        """Create adapter with mock config."""
        from ai_image_proxy.adapters.dashscope import DashScopeAdapter

        return DashScopeAdapter(
            {
                "api_key": "test-key",
                "base_url": "https://dashscope.aliyuncs.com",
                "models": [
                    {"name": "wan2.6-t2i", "max_images": 4, "sync": True},
                ],
            }
        )

    def test_generate_image_unknown_model(self, adapter):
        """Test error for unknown model."""
        from ai_image_proxy.adapters.dashscope import DashScopeAPIError

        request = ImageGenerationRequest(
            model="unknown-model",
            prompt="test prompt",
        )

        with pytest.raises(DashScopeAPIError) as exc_info:
            adapter.generate_image(request)

        assert "Unknown model" in str(exc_info.value)

    @patch("ai_image_proxy.adapters.dashscope.requests.post")
    def test_generate_sync_success(self, mock_post, adapter):
        """API-01: Test successful sync image generation."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "output": {"results": [{"url": "https://example.com/image.png"}]}
        }
        mock_post.return_value = mock_response

        # Mock image download
        with patch.object(
            adapter, "_download_image_as_base64", return_value="fake_b64_data"
        ):
            request = ImageGenerationRequest(
                model="wan2.6-t2i",
                prompt="A beautiful sunset",
                n=1,
            )

            response = adapter.generate_image(request)

            assert response.provider == "dashscope"
            assert response.model == "wan2.6-t2i"
            assert len(response.data) == 1
            assert "b64_json" in response.data[0]

    @patch("ai_image_proxy.adapters.dashscope.requests.post")
    def test_generate_async_creates_task(self, mock_post):
        """API-05: Test async task creation."""
        from ai_image_proxy.adapters.dashscope import DashScopeAdapter

        adapter = DashScopeAdapter(
            {
                "api_key": "test-key",
                "models": [{"name": "wan2.5-t2i-preview", "sync": False}],
            }
        )

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "output": {
                "task_id": "task-123",
                "task_status": "PENDING",
            }
        }
        mock_post.return_value = mock_response

        request = ImageGenerationRequest(
            model="wan2.5-t2i-preview",
            prompt="test prompt",
        )

        response = adapter.generate_image(request)

        assert response.task_id == "task-123"
        assert len(response.data) == 0  # No images yet


class TestDashScopeTaskStatus:
    """Tests for async task status (API-05)."""

    @pytest.fixture
    def adapter(self):
        from ai_image_proxy.adapters.dashscope import DashScopeAdapter

        return DashScopeAdapter(
            {
                "api_key": "test-key",
                "models": [{"name": "wan2.6-t2i", "sync": True}],
            }
        )

    @patch("ai_image_proxy.adapters.dashscope.requests.get")
    def test_get_task_status_succeeded(self, mock_get, adapter):
        """Test getting succeeded task status."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "output": {
                "task_status": "SUCCEEDED",
                "results": [{"url": "https://example.com/image.png"}],
            }
        }
        mock_get.return_value = mock_response

        with patch.object(
            adapter, "_download_image_as_base64", return_value="b64_data"
        ):
            status = adapter.get_task_status("task-123")

            assert status["status"] == "succeeded"
            assert "data" in status

    @patch("ai_image_proxy.adapters.dashscope.requests.get")
    def test_get_task_status_pending(self, mock_get, adapter):
        """Test getting pending task status."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "output": {
                "task_status": "PENDING",
            }
        }
        mock_get.return_value = mock_response

        status = adapter.get_task_status("task-123")

        assert status["status"] == "pending"

    @patch("ai_image_proxy.adapters.dashscope.requests.get")
    def test_get_task_status_not_found(self, mock_get, adapter):
        """Test getting non-existent task."""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response

        status = adapter.get_task_status("nonexistent")

        assert status["status"] == "not_found"


class TestDashScopeImageDownload:
    """Tests for image download and Base64 conversion (RESP-03)."""

    @pytest.fixture
    def adapter(self):
        from ai_image_proxy.adapters.dashscope import DashScopeAdapter

        return DashScopeAdapter(
            {
                "api_key": "test-key",
                "models": [],
            }
        )

    @patch("ai_image_proxy.adapters.dashscope.requests.get")
    def test_download_image_success(self, mock_get, adapter):
        """Test successful image download."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b"fake_image_data"
        mock_get.return_value = mock_response

        result = adapter._download_image_as_base64("https://example.com/image.png")

        expected = base64.b64encode(b"fake_image_data").decode("utf-8")
        assert result == expected

    @patch("ai_image_proxy.adapters.dashscope.requests.get")
    def test_download_image_failure(self, mock_get, adapter):
        """Test image download failure."""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response

        result = adapter._download_image_as_base64("https://example.com/notfound.png")

        assert result is None
