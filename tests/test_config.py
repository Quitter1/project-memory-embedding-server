"""测试配置加载和环境变量覆盖。"""

import os
import sys
import pytest

# 确保 src 在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from embedding_server.config import load_config, AppConfig, ServerConfig, ModelConfig


class TestConfigLoading:
    """测试从 YAML 文件加载配置。"""

    def test_load_default_config(self):
        config = load_config("config.example.yml")
        assert config.server.host == "127.0.0.1"
        assert config.server.port == 8008
        assert config.model.name == "BAAI/bge-m3"
        assert config.model.expected_dim == 1024
        assert config.model.normalize_embeddings is True

    def test_config_types(self):
        config = load_config("config.example.yml")
        assert isinstance(config.server.port, int)
        assert isinstance(config.model.expected_dim, int)
        assert isinstance(config.model.max_text_length, int)
        assert isinstance(config.model.max_batch_size, int)
        assert isinstance(config.model.normalize_embeddings, bool)


class TestEnvOverride:
    """测试环境变量覆盖配置。"""

    def test_env_override_host(self, monkeypatch):
        monkeypatch.setenv("PROJECT_MEMORY_EMBED_HOST", "0.0.0.0")
        config = load_config("config.example.yml")
        assert config.server.host == "0.0.0.0"

    def test_env_override_port(self, monkeypatch):
        monkeypatch.setenv("PROJECT_MEMORY_EMBED_PORT", "9999")
        config = load_config("config.example.yml")
        assert config.server.port == 9999

    def test_env_override_model(self, monkeypatch):
        monkeypatch.setenv("PROJECT_MEMORY_EMBED_MODEL", "other-model")
        config = load_config("config.example.yml")
        assert config.model.name == "other-model"

    def test_env_override_device(self, monkeypatch):
        monkeypatch.setenv("PROJECT_MEMORY_EMBED_DEVICE", "cuda")
        config = load_config("config.example.yml")
        assert config.model.device == "cuda"

    def test_env_override_max_text_length(self, monkeypatch):
        monkeypatch.setenv("PROJECT_MEMORY_EMBED_MAX_TEXT_LENGTH", "4000")
        config = load_config("config.example.yml")
        assert config.model.max_text_length == 4000

    def test_env_override_max_batch_size(self, monkeypatch):
        monkeypatch.setenv("PROJECT_MEMORY_EMBED_MAX_BATCH_SIZE", "16")
        config = load_config("config.example.yml")
        assert config.model.max_batch_size == 16
