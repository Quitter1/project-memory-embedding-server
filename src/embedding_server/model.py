import logging
import time
from sentence_transformers import SentenceTransformer

from .config import ModelConfig

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """封装 sentence-transformers 模型，提供 embed_text / embed_batch 接口。"""

    def __init__(self, config: ModelConfig):
        self._config = config
        self._model: SentenceTransformer | None = None

    def load(self) -> None:
        """加载模型到内存。CPU 模式下首次加载会较慢。"""
        logger.info(
            "正在加载模型: name=%s, device=%s, normalize=%s",
            self._config.name,
            self._config.device,
            self._config.normalize_embeddings,
        )
        start = time.perf_counter()
        self._model = SentenceTransformer(
            self._config.name,
            device=self._config.device,
        )
        elapsed = time.perf_counter() - start
        logger.info(
            "模型加载完成: name=%s, dim=%s, elapsed_sec=%.1f",
            self._config.name,
            self.dim,
            elapsed,
        )
        self._validate_dimension()

    def _validate_dimension(self) -> None:
        """校验模型实际维度与期望维度是否一致。"""
        actual = self.dim
        expected = self._config.expected_dim
        if actual != expected:
            logger.warning(
                "模型维度不匹配: expected=%d, actual=%d。请检查配置 expected_dim。",
                expected,
                actual,
            )

    @property
    def dim(self) -> int:
        if self._model is None:
            return 0
        return self._model.get_sentence_embedding_dimension()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def embed_text(self, text: str) -> list[float]:
        """对单条文本进行向量化。"""
        if self._model is None:
            raise RuntimeError("模型尚未加载")

        start = time.perf_counter()
        embedding = self._model.encode(
            text,
            normalize_embeddings=self._config.normalize_embeddings,
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        result = embedding.tolist()
        logger.info(
            "embed_text: ok, text_length=%d, dim=%d, elapsed_ms=%d",
            len(text),
            len(result),
            elapsed_ms,
        )
        return result

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """对批量文本进行向量化。"""
        if self._model is None:
            raise RuntimeError("模型尚未加载")

        start = time.perf_counter()
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=self._config.normalize_embeddings,
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        results = embeddings.tolist()
        total_chars = sum(len(t) for t in texts)
        logger.info(
            "embed_batch: ok, batch_size=%d, total_chars=%d, dim=%d, elapsed_ms=%d",
            len(texts),
            total_chars,
            len(results[0]) if results else 0,
            elapsed_ms,
        )
        return results
