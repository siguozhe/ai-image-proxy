"""Shared pytest fixtures for AI Image Proxy tests."""

import pytest
from unittest.mock import MagicMock


@pytest.fixture
def mock_config():
    """Mock configuration for testing."""
    return {
        "server": {"host": "0.0.0.0", "port": 8080, "debug": False},
        "providers": {
            "dashscope": {
                "enabled": True,
                "prefix": "dashscope-",
                "api_key": "test-dashscope-key",
                "base_url": "https://dashscope.aliyuncs.com",
            },
            "volcengine": {
                "enabled": True,
                "prefix": "volcengine-",
                "api_key": "test-volcengine-key",
                "base_url": "https://ark.cn-beijing.volces.com/api/v3",
            },
        },
    }


@pytest.fixture
def mock_adapter():
    """Mock provider adapter for testing."""
    adapter = MagicMock()
    adapter.provider_name = "test-provider"
    adapter.get_supported_models.return_value = {
        "test-model": {"max_images": 4, "default_size": "1024x1024"}
    }
    return adapter


@pytest.fixture
def app_client(mock_config):
    """Flask test client with mocked dependencies."""
    from flask import Flask

    app = Flask(__name__)
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client
