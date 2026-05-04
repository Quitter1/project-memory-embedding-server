"""使用 mock 模型测试 EmbeddingModel 接口。"""

import sys
import os
import pytest
from unittest.mock import MagicMock, patch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from embedding_server.config import ModelConfig
from embedding_server.model import EmbeddingModel


@pytest.fixture
def model_config():
    return ModelConfig(
        name="mock-model",
        provider="sentence-transformers",
        device="cpu",
        expected_dim=1024,
        normalize_embeddings=True,
        max_text_length=8000,
        max_batch_size=32,
    )


@pytest.fixture
def mock_transformer():
    """创建一个 mock SentenceTransformer。"""
    mock = MagicMock()

    def mock_encode(texts, normalize_embeddings=False):
        if isinstance(texts, str):
            return np.ones(1024, dtype=np.float32)
        else:
            return np.ones((len(texts), 1024), dtype=np.float32)

    mock.get_sentence_embedding_dimension.return_value = 1024
    mock.encode.side_effect = mock_encode
    return mock


class TestEmbeddingModelMock:
    """使用 mock 测试 EmbeddingModel。"""

    def test_load_sets_loaded_flag(self, model_config, mock_transformer):
        with patch(
            "embedding_server.model.SentenceTransformer",
            return_value=mock_transformer,
        ):
            model = EmbeddingModel(model_config)
            model.load()
            assert model.loaded is True
            assert model.dim == 1024

    def test_dim_before_load(self, model_config):
        model = EmbeddingModel(model_config)
        assert model.dim == 0
        assert model.loaded is False

    def test_embed_text_returns_list_of_float(self, model_config, mock_transformer):
        with patch(
            "embedding_server.model.SentenceTransformer",
            return_value=mock_transformer,
        ):
            model = EmbeddingModel(model_config)
            model.load()
            result = model.embed_text("hello")
            assert isinstance(result, list)
            assert len(result) == 1024
            assert all(isinstance(v, float) for v in result)

    def test_embed_batch_returns_list_of_list_of_float(
        self, model_config, mock_transformer
    ):
        with patch(
            "embedding_server.model.SentenceTransformer",
            return_value=mock_transformer,
        ):
            model = EmbeddingModel(model_config)
            model.load()
            result = model.embed_batch(["hello", "world"])
            assert isinstance(result, list)
            assert len(result) == 2
            assert all(len(v) == 1024 for v in result)
            assert all(isinstance(v, float) for v in result[0])

    def test_embed_text_raises_when_not_loaded(self, model_config):
        model = EmbeddingModel(model_config)
        with pytest.raises(RuntimeError, match="模型尚未加载"):
            model.embed_text("hello")

    def test_embed_batch_raises_when_not_loaded(self, model_config):
        model = EmbeddingModel(model_config)
        with pytest.raises(RuntimeError, match="模型尚未加载"):
            model.embed_batch(["hello", "world"])
