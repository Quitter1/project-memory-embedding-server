from pydantic import BaseModel, field_validator


class EmbedTextRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_be_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("text 不能为空")
        return v


class EmbedBatchRequest(BaseModel):
    texts: list[str]

    @field_validator("texts")
    @classmethod
    def texts_must_be_non_empty_list(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("texts 不能为空列表")
        for i, t in enumerate(v):
            if not t or not t.strip():
                raise ValueError(f"texts[{i}] 不能为空")
        return v


class EmbedTextResponse(BaseModel):
    vector: list[float]
    dim: int
    model: str
    provider: str


class EmbedBatchResponse(BaseModel):
    vectors: list[list[float]]
    dim: int
    model: str
    provider: str


class HealthResponse(BaseModel):
    ok: bool
    provider: str | None = None
    model: str | None = None
    device: str | None = None
    dim: int | None = None
    loaded: bool = False
    error: dict | None = None


class ErrorResponse(BaseModel):
    ok: bool = False
    error: dict
