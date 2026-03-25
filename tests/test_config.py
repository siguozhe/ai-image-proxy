"""Tests for configuration module (CONF-01~04)"""
import os
import pytest
import tempfile
from pathlib import Path

from ai_image_proxy.config import Config, ConfigError, load_config


class TestConfigLoading:
    """CONF-01: User can configure API keys via config.yaml file"""

    def test_yaml_api_key_loading(self, tmp_path):
        """Test that API keys are loaded from YAML config"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
server:
  port: 8080
providers:
  dashscope:
    enabled: true
    prefix: "dashscope-"
    api_key: "test-key-123"
    base_url: "https://dashscope.aliyuncs.com"
""")
        config = Config(str(config_file))
        assert config.get_provider_config("dashscope")["api_key"] == "test-key-123"

    def test_load_config_function(self, tmp_path):
        """Test load_config convenience function"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
server:
  port: 8080
providers:
  dashscope:
    enabled: true
    api_key: "key"
    base_url: "https://example.com"
""")
        config = load_config(str(config_file))
        assert config.server["port"] == 8080


class TestEnvOverride:
    """CONF-02: User can override config values via environment variables"""

    def test_env_var_expansion(self, tmp_path, monkeypatch):
        """Test ${VAR} expansion to environment variable"""
        monkeypatch.setenv("TEST_API_KEY", "env-key-456")

        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
server:
  port: 8080
providers:
  dashscope:
    enabled: true
    api_key: "${TEST_API_KEY}"
    base_url: "https://example.com"
""")
        config = Config(str(config_file))
        assert config.get_provider_config("dashscope")["api_key"] == "env-key-456"

    def test_env_var_with_default(self, tmp_path, monkeypatch):
        """Test ${VAR:-default} syntax"""
        # VAR not set, should use default
        monkeypatch.delenv("NONEXISTENT_KEY", raising=False)

        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
server:
  port: 8080
providers:
  dashscope:
    enabled: true
    api_key: "${NONEXISTENT_KEY:-fallback-key}"
    base_url: "https://example.com"
""")
        config = Config(str(config_file))
        assert config.get_provider_config("dashscope")["api_key"] == "fallback-key"


class TestMissingConfig:
    """CONF-03: Service fails fast with clear error if required config is missing"""

    def test_missing_config_file(self):
        """Test error when config file does not exist"""
        with pytest.raises(ConfigError) as exc_info:
            Config("/nonexistent/config.yaml")

        assert "Configuration file not found" in str(exc_info.value)

    def test_missing_api_key(self, tmp_path):
        """Test error when required API key is missing"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
server:
  port: 8080
providers:
  dashscope:
    enabled: true
    api_key: ""
    base_url: "https://example.com"
""")
        with pytest.raises(ConfigError) as exc_info:
            Config(str(config_file))

        assert "Missing API key" in str(exc_info.value)

    def test_missing_server_section(self, tmp_path):
        """Test error when server section is missing"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
providers:
  dashscope:
    enabled: false
""")
        with pytest.raises(ConfigError) as exc_info:
            Config(str(config_file))

        assert "Missing 'server' section" in str(exc_info.value)

    def test_no_providers_configured(self, tmp_path):
        """Test error when no providers are configured"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
server:
  port: 8080
providers: {}
""")
        with pytest.raises(ConfigError) as exc_info:
            Config(str(config_file))

        assert "No providers configured" in str(exc_info.value)


class TestMultiProvider:
    """CONF-04: Config file supports both DashScope and Volcengine provider settings"""

    def test_multi_provider_config(self, tmp_path):
        """Test that both providers are configured"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
server:
  port: 8080
providers:
  dashscope:
    enabled: true
    prefix: "dashscope-"
    api_key: "dashscope-key"
    base_url: "https://dashscope.aliyuncs.com"
  volcengine:
    enabled: true
    prefix: "volcengine-"
    api_key: "volcengine-key"
    base_url: "https://ark.cn-beijing.volces.com/api/v3"
""")
        config = Config(str(config_file))

        assert "dashscope" in config.providers
        assert "volcengine" in config.providers
        assert config.get_provider_config("dashscope")["prefix"] == "dashscope-"
        assert config.get_provider_config("volcengine")["prefix"] == "volcengine-"

    def test_get_enabled_providers(self, tmp_path):
        """Test getting only enabled providers"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
server:
  port: 8080
providers:
  dashscope:
    enabled: true
    api_key: "key1"
    base_url: "https://example.com"
  volcengine:
    enabled: false
    api_key: "key2"
    base_url: "https://example.com"
""")
        config = Config(str(config_file))

        enabled = config.get_enabled_providers()
        assert "dashscope" in enabled
        assert "volcengine" not in enabled

    def test_get_models_with_prefixes(self, tmp_path):
        """Test that models are returned with prefixed names"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
server:
  port: 8080
providers:
  dashscope:
    enabled: true
    prefix: "dashscope-"
    api_key: "key"
    base_url: "https://example.com"
    models:
      - name: "wan2.6-t2i"
        max_images: 4
""")
        config = Config(str(config_file))

        models = config.get_models()
        assert "dashscope-wan2.6-t2i" in models
        assert models["dashscope-wan2.6-t2i"]["provider"] == "dashscope"
        assert models["dashscope-wan2.6-t2i"]["original_name"] == "wan2.6-t2i"
