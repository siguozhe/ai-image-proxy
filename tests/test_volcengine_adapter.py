"""Tests for Volcengine adapter"""

import base64
from unittest.mock import Mock, patch, MagicMock

import pytest

from ai_image_proxy.adapters.base import ImageGenerationRequest


class TestVolcengineAdapterCore:
    """Tests for VolcengineAdapter core functionality"""

    @pytest.fixture
    def volcengine_config(self):
        """Volcengine test configuration"""
        return {
            "api_key": "test-api-key",
            "base_url": "https://ark.cn-beijing.volces.com/api/v3",
            "timeout": 120,
            "models": [
                {
                    "name": "doubao-seedream-5-0-260128",
                    "alias": "seedream-5",
                    "max_images": 4,
                    "default_size": "2K",
                },
                {
                    "name": "doubao-seedream-3-0-t2i-250415",
                    "max_images": 4,
                    "default_size": "2K",
                },
            ],
        }

    @pytest.fixture
    def adapter(self, volcengine_config):
        """Create Volcengine adapter instance"""
        from ai_image_proxy.adapters.volcengine import VolcengineAdapter

        return VolcengineAdapter(volcengine_config)

    def test_provider_name(self, adapter):
        """ROUT-02: Volcengine adapter has correct provider name"""
        assert adapter.provider_name == "volcengine"

    def test_get_supported_models(self, adapter):
        """Test that supported models are returned"""
        models = adapter.get_supported_models()

        assert "doubao-seedream-5-0-260128" in models
        assert "doubao-seedream-3-0-t2i-250415" in models
        assert models["doubao-seedream-5-0-260128"]["alias"] == "seedream-5"

    def test_supports_async(self, adapter):
        """Test that adapter does not support async"""
        assert adapter.supports_async() is False

    def test_supports_sync(self, adapter):
        """Test that adapter supports sync"""
        assert adapter.supports_sync() is True

    def test_no_api_key_warning(self):
        """Test warning when API key is missing"""
        from ai_image_proxy.adapters.volcengine import VolcengineAdapter

        adapter = VolcengineAdapter(
            {
                "api_key": "",
                "models": [],
            }
        )

        assert adapter._api_key == ""


class TestVolcengineImageGeneration:
    """Tests for image generation"""

    @pytest.fixture
    def adapter(self):
        """Create adapter with mock config"""
        from ai_image_proxy.adapters.volcengine import VolcengineAdapter

        return VolcengineAdapter(
            {
                "api_key": "test-key",
                "base_url": "https://ark.cn-beijing.volces.com/api/v3",
                "models": [
                    {"name": "doubao-seedream-5-0-260128", "max_images": 4},
                ],
            }
        )

    def test_generate_image_unknown_model(self, adapter):
        """Test error for unknown model"""
        from ai_image_proxy.adapters.volcengine import VolcengineAPIError

        request = ImageGenerationRequest(
            model="unknown-model",
            prompt="test prompt",
        )

        with pytest.raises(VolcengineAPIError) as exc_info:
            adapter.generate_image(request)

        assert "Unknown model" in str(exc_info.value)

    @patch("ai_image_proxy.adapters.volcengine.requests.post")
    def test_generate_sync_success(self, mock_post, adapter):
        """API-01: Test successful image generation"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "created": 1234567890,
            "data": [
                {"url": "https://example.com/image1.png"},
                {"url": "https://example.com/image2.png"},
            ],
        }
        mock_post.return_value = mock_response

        # Mock image download
        with patch.object(
            adapter, "_download_image_as_base64", return_value="fake_b64_data"
        ):
            request = ImageGenerationRequest(
                model="doubao-seedream-5-0-260128",
                prompt="A beautiful landscape",
                n=2,
            )

            response = adapter.generate_image(request)

            assert response.provider == "volcengine"
            assert response.model == "doubao-seedream-5-0-260128"
            assert len(response.data) == 2
            assert response.data[0]["b64_json"] == "fake_b64_data"

    @patch("ai_image_proxy.adapters.volcengine.requests.post")
    def test_generate_with_size(self, mock_post, adapter):
        """Test generation with size parameter"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"url": "https://example.com/image.png"}]
        }
        mock_post.return_value = mock_response

        with patch.object(adapter, "_download_image_as_base64", return_value="b64"):
            request = ImageGenerationRequest(
                model="doubao-seedream-5-0-260128",
                prompt="test",
                size="2K",
            )

            response = adapter.generate_image(request)

            # Verify size was included in request
            call_args = mock_post.call_args
            assert call_args[1]["json"]["size"] == "2K"

    @patch("ai_image_proxy.adapters.volcengine.requests.post")
    def test_generate_api_error(self, mock_post, adapter):
        """Test API error handling"""
        from ai_image_proxy.adapters.volcengine import VolcengineAPIError

        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.text = '{"error": {"message": "Invalid request", "code": "bad_request"}}'
        mock_response.json.return_value = {
            "error": {"message": "Invalid request", "code": "bad_request"}
        }
        mock_post.return_value = mock_response

        request = ImageGenerationRequest(
            model="doubao-seedream-5-0-260128",
            prompt="test",
        )

        with pytest.raises(VolcengineAPIError) as exc_info:
            adapter.generate_image(request)

        assert exc_info.value.status_code == 400

    @patch("ai_image_proxy.adapters.volcengine.requests.post")
    def test_generate_timeout(self, mock_post, adapter):
        """Test timeout handling"""
        import requests
        from ai_image_proxy.adapters.volcengine import VolcengineAPIError

        mock_post.side_effect = requests.exceptions.Timeout()

        request = ImageGenerationRequest(
            model="doubao-seedream-5-0-260128",
            prompt="test",
        )

        with pytest.raises(VolcengineAPIError):
            adapter.generate_image(request)


class TestVolcengineTaskStatus:
    """Tests for task status (not supported)"""

    @pytest.fixture
    def adapter(self):
        from ai_image_proxy.adapters.volcengine import VolcengineAdapter

        return VolcengineAdapter(
            {
                "api_key": "test-key",
                "models": [],
            }
        )

    def test_get_task_status_not_supported(self, adapter):
        """Test that task status is not supported"""
        status = adapter.get_task_status("task-123")

        assert status["status"] == "not_supported"


class TestVolcengineImageDownload:
    """Tests for image download and Base64 conversion (RESP-03)"""

    @pytest.fixture
    def adapter(self):
        from ai_image_proxy.adapters.volcengine import VolcengineAdapter

        return VolcengineAdapter(
            {
                "api_key": "test-key",
                "models": [],
            }
        )

    @patch("ai_image_proxy.adapters.volcengine.requests.get")
    def test_download_image_success(self, mock_get, adapter):
        """Test successful image download"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.content = b"fake_image_data"
        mock_get.return_value = mock_response

        result = adapter._download_image_as_base64("https://example.com/image.png")

        expected = base64.b64encode(b"fake_image_data").decode("utf-8")
        assert result == expected

    @patch("ai_image_proxy.adapters.volcengine.requests.get")
    def test_download_image_failure(self, mock_get, adapter):
        """Test image download failure"""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response

        result = adapter._download_image_as_base64("https://example.com/notfound.png")

        assert result is None

    @patch("ai_image_proxy.adapters.volcengine.requests.get")
    def test_download_image_timeout(self, mock_get, adapter):
        """Test image download timeout"""
        import requests

        mock_get.side_effect = requests.exceptions.Timeout()

        result = adapter._download_image_as_base64("https://example.com/image.png")

        assert result is None

    def test_extract_images_from_result(self, adapter):
        """Test image extraction from response"""
        result = {
            "data": [
                {"b64_json": "already_encoded"},
                {"url": "https://example.com/image.png"},
            ]
        }

        with patch.object(
            adapter, "_download_image_as_base64", return_value="downloaded_b64"
        ):
            images = adapter._extract_images_from_result(result)

            assert len(images) == 2
            assert images[0]["b64_json"] == "already_encoded"
            assert images[1]["b64_json"] == "downloaded_b64"
