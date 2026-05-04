import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8008
    log_level: str = "INFO"


@dataclass
class ModelConfig:
    name: str = "BAAI/bge-m3"
    provider: str = "sentence-transformers"
    device: str = "cpu"
    expected_dim: int = 1024
    normalize_embeddings: bool = True
    max_text_length: int = 8000
    max_batch_size: int = 32


@dataclass
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


def _env_override(config: AppConfig) -> AppConfig:
    """环境变量覆盖配置值。"""
    overrides = {
        "PROJECT_MEMORY_EMBED_HOST": ("server", "host", str),
        "PROJECT_MEMORY_EMBED_PORT": ("server", "port", int),
        "PROJECT_MEMORY_EMBED_MODEL": ("model", "name", str),
        "PROJECT_MEMORY_EMBED_DEVICE": ("model", "device", str),
        "PROJECT_MEMORY_EMBED_MAX_TEXT_LENGTH": ("model", "max_text_length", int),
        "PROJECT_MEMORY_EMBED_MAX_BATCH_SIZE": ("model", "max_batch_size", int),
    }
    for env_key, (section, field_name, cast) in overrides.items():
        val = os.getenv(env_key)
        if val is not None:
            section_obj = getattr(config, section)
            setattr(section_obj, field_name, cast(val))
    return config


def load_config(config_path: str | None = None) -> AppConfig:
    """从 YAML 文件加载配置，支持环境变量覆盖。"""
    if config_path is None:
        config_path = os.getenv("PROJECT_MEMORY_EMBED_CONFIG", "config.example.yml")

    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    else:
        raw = {}

    server_raw = raw.get("server", {})
    model_raw = raw.get("model", {})

    server = ServerConfig(
        host=server_raw.get("host", "127.0.0.1"),
        port=server_raw.get("port", 8008),
        log_level=server_raw.get("log_level", "INFO"),
    )
    model = ModelConfig(
        name=model_raw.get("name", "BAAI/bge-m3"),
        provider=model_raw.get("provider", "sentence-transformers"),
        device=model_raw.get("device", "cpu"),
        expected_dim=model_raw.get("expected_dim", 1024),
        normalize_embeddings=model_raw.get("normalize_embeddings", True),
        max_text_length=model_raw.get("max_text_length", 8000),
        max_batch_size=model_raw.get("max_batch_size", 32),
    )

    config = AppConfig(server=server, model=model)
    config = _env_override(config)
    return config
