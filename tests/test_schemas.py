"""测试 Pydantic schema 校验。"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from embedding_server.schemas import EmbedTextRequest, EmbedBatchRequest


class TestEmbedTextSchema:
    """测试 /embed_text 请求校验。"""

    def test_valid_text(self):
        req = EmbedTextRequest(text="hello world")
        assert req.text == "hello world"

    def test_empty_text(self):
        with pytest.raises(Exception):
            EmbedTextRequest(text="")

    def test_whitespace_only_text(self):
        with pytest.raises(Exception):
            EmbedTextRequest(text="   ")

    def test_chinese_text(self):
        req = EmbedTextRequest(text="商品图上传到页面")
        assert req.text == "商品图上传到页面"


class TestEmbedBatchSchema:
    """测试 /embed_batch 请求校验。"""

    def test_valid_batch(self):
        req = EmbedBatchRequest(texts=["hello", "world"])
        assert len(req.texts) == 2

    def test_empty_list(self):
        with pytest.raises(Exception):
            EmbedBatchRequest(texts=[])

    def test_empty_string_in_batch(self):
        with pytest.raises(Exception):
            EmbedBatchRequest(texts=["hello", ""])

    def test_whitespace_string_in_batch(self):
        with pytest.raises(Exception):
            EmbedBatchRequest(texts=["hello", "   "])

    def test_single_text_batch(self):
        req = EmbedBatchRequest(texts=["only one"])
        assert len(req.texts) == 1
