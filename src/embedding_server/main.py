import argparse
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import load_config
from .errors import AppError, app_error_handler, general_exception_handler
from .logging_utils import setup_logging
from .model import EmbeddingModel
from .schemas import (
    EmbedTextRequest,
    EmbedTextResponse,
    EmbedBatchRequest,
    EmbedBatchResponse,
    HealthResponse,
)

logger = logging.getLogger(__name__)

# 全局模型实例
_model: EmbeddingModel | None = None
_config = load_config()


def get_config():
    global _config
    return _config


def get_model() -> EmbeddingModel:
    global _model
    if _model is None:
        raise AppError(
            code="model_not_loaded",
            message="模型尚未加载",
            status_code=503,
        )
    return _model


def _do_startup():
    global _config, _model
    _config = load_config()
    setup_logging(_config.server.log_level)

    logger.info(
        "服务启动中: host=%s, port=%d",
        _config.server.host,
        _config.server.port,
    )

    try:
        _model = EmbeddingModel(_config.model)
        _model.load()
    except Exception:
        logger.exception("模型加载失败")
        _model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    _do_startup()
    yield


# ---- FastAPI 应用 ----

app = FastAPI(
    title="Project Memory Embedding Server",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

# 注册异常处理器
app.add_exception_handler(AppError, app_error_handler)
app.add_exception_handler(Exception, general_exception_handler)


@app.get("/health", response_model=HealthResponse)
async def health():
    model = _model
    if model is not None and model.loaded:
        return HealthResponse(
            ok=True,
            provider=_config.model.provider,
            model=_config.model.name,
            device=_config.model.device,
            dim=model.dim,
            loaded=True,
        )
    return JSONResponse(
        status_code=503,
        content={
            "ok": False,
            "error": {
                "code": "model_load_failed",
                "message": "Embedding model is not available",
            },
        },
    )


@app.post("/embed_text", response_model=EmbedTextResponse)
async def embed_text(req: EmbedTextRequest):
    model = get_model()
    cfg = get_config().model

    if len(req.text) > cfg.max_text_length:
        raise AppError(
            code="text_too_long",
            message=f"文本长度 {len(req.text)} 超过限制 {cfg.max_text_length}",
            status_code=400,
        )

    try:
        vector = model.embed_text(req.text)
    except Exception:
        logger.exception("embed_text 失败")
        raise AppError(
            code="embedding_failed",
            message="向量化失败",
            status_code=500,
        )

    return EmbedTextResponse(
        vector=vector,
        dim=len(vector),
        model=cfg.name,
        provider=cfg.provider,
    )


@app.post("/embed_batch", response_model=EmbedBatchResponse)
async def embed_batch(req: EmbedBatchRequest):
    model = get_model()
    cfg = get_config().model

    if len(req.texts) > cfg.max_batch_size:
        raise AppError(
            code="batch_too_large",
            message=f"批量大小 {len(req.texts)} 超过限制 {cfg.max_batch_size}",
            status_code=400,
        )

    for i, t in enumerate(req.texts):
        if len(t) > cfg.max_text_length:
            raise AppError(
                code="text_too_long",
                message=f"texts[{i}] 长度 {len(t)} 超过限制 {cfg.max_text_length}",
                status_code=400,
            )

    try:
        vectors = model.embed_batch(req.texts)
    except Exception:
        logger.exception("embed_batch 失败")
        raise AppError(
            code="embedding_failed",
            message="批量向量化失败",
            status_code=500,
        )

    return EmbedBatchResponse(
        vectors=vectors,
        dim=len(vectors[0]) if vectors else 0,
        model=cfg.name,
        provider=cfg.provider,
    )


def main():
    parser = argparse.ArgumentParser(description="Project Memory Embedding Server")
    parser.add_argument(
        "--config",
        default=None,
        help="配置文件路径 (默认: config.example.yml 或环境变量 PROJECT_MEMORY_EMBED_CONFIG)",
    )
    args = parser.parse_args()

    global _config
    _config = load_config(args.config)
    setup_logging(_config.server.log_level)

    import uvicorn

    uvicorn.run(
        "embedding_server.main:app",
        host=_config.server.host,
        port=_config.server.port,
        log_level=_config.server.log_level.lower(),
    )


if __name__ == "__main__":
    main()
