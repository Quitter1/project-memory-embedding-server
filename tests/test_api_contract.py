"""API 契约测试 — 使用 FastAPI TestClient + mock 模型。"""

import sys
import os
import pytest
from unittest.mock import MagicMock, patch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi.testclient import TestClient

# 在导入 main 之前 mock 掉 SentenceTransformer
mock_st = MagicMock()
mock_st.get_sentence_embedding_dimension.return_value = 1024

def mock_encode(texts, normalize_embeddings=False):
    if isinstance(texts, str):
        return np.ones(1024, dtype=np.float32)
    else:
        return np.ones((len(texts), 1024), dtype=np.float32)

mock_st.encode.side_effect = mock_encode

with patch(
    "embedding_server.model.SentenceTransformer",
    return_value=mock_st,
):
    from embedding_server.main import app, _model

    # 手动触发 startup 加载
    from embedding_server.config import load_config
    from embedding_server.model import EmbeddingModel

    config = load_config("config.example.yml")
    m = EmbeddingModel(config.model)
    m._model = mock_st
    import embedding_server.main as main_mod
    main_mod._model = m
    main_mod._config = config


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoint:
    """测试 /health 端点。"""

    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["loaded"] is True
        assert data["dim"] == 1024
        assert data["model"] == "BAAI/bge-m3"


class TestEmbedTextEndpoint:
    """测试 /embed_text 端点。"""

    def test_embed_text_success(self, client):
        resp = client.post("/embed_text", json={"text": "hello"})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["vector"]) == 1024
        assert data["dim"] == 1024
        assert data["model"] == "BAAI/bge-m3"
        assert data["provider"] == "sentence-transformers"

    def test_embed_text_empty(self, client):
        resp = client.post("/embed_text", json={"text": ""})
        assert resp.status_code == 422

    def test_embed_text_missing(self, client):
        resp = client.post("/embed_text", json={})
        assert resp.status_code == 422

    def test_embed_text_too_long(self, client):
        long_text = "x" * 9000
        resp = client.post("/embed_text", json={"text": long_text})
        assert resp.status_code == 400
        data = resp.json()
        assert data["ok"] is False
        assert data["error"]["code"] == "text_too_long"


class TestEmbedBatchEndpoint:
    """测试 /embed_batch 端点。"""

    def test_embed_batch_success(self, client):
        resp = client.post("/embed_batch", json={"texts": ["hello", "world"]})
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["vectors"]) == 2
        assert data["dim"] == 1024

    def test_embed_batch_empty_list(self, client):
        resp = client.post("/embed_batch", json={"texts": []})
        assert resp.status_code == 422

    def test_embed_batch_empty_string(self, client):
        resp = client.post("/embed_batch", json={"texts": ["hello", ""]})
        assert resp.status_code == 422

    def test_embed_batch_too_large(self, client):
        texts = ["x"] * 100
        resp = client.post("/embed_batch", json={"texts": texts})
        assert resp.status_code == 400
        data = resp.json()
        assert data["error"]["code"] == "batch_too_large"


class TestErrorResponseFormat:
    """测试错误响应格式。"""

    def test_error_response_structure(self, client):
        long_text = "x" * 9000
        resp = client.post("/embed_text", json={"text": long_text})
        data = resp.json()
        assert "ok" in data
        assert data["ok"] is False
        assert "error" in data
        assert "code" in data["error"]
        assert "message" in data["error"]

    def test_not_found(self, client):
        resp = client.get("/nonexistent")
        assert resp.status_code == 404
