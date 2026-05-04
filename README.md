# Project Memory Embedding Server

本地 HTTP embedding 服务，基于 `sentence-transformers` + `FastAPI`，为 `project-memory-mcp` 提供文本向量化能力。

默认模型: `BAAI/bge-m3`，输出维度 1024，L2 归一化。

## 环境要求

- Python 3.10+
- 建议使用虚拟环境

## 快速开始

### 1. 创建虚拟环境

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 2. 安装依赖

```powershell
pip install -r requirements.txt
```

> **注意**: `torch` 和 `sentence-transformers` 包较大，首次安装可能需要几分钟。

### 3. 可选：使用 HF 镜像

国内环境建议设置 HuggingFace 镜像加速模型下载：

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
```

### 4. 启动服务

```powershell
python -m embedding_server.main --config config.example.yml
```

或直接使用 uvicorn：

```powershell
uvicorn embedding_server.main:app --host 127.0.0.1 --port 8008
```

> **注意**: CPU 模式下首次加载 `BAAI/bge-m3` 模型可能需要 1-3 分钟，这是正常现象。模型会下载到本地缓存目录，后续启动会快很多。

### 5. 验证服务

```powershell
python scripts/check_server.py --text "商品图上传到页面"
```

期望输出：

```
health: ok
model: BAAI/bge-m3
provider: sentence-transformers
dim: 1024
embed_text: ok
vector_dim: 1024
norm: 1.0000
elapsed_ms: 123
first_5: [0.0234, -0.0156, ...]
```

## API 接口

### GET /health

```powershell
curl http://127.0.0.1:8008/health
```

返回示例：

```json
{
  "ok": true,
  "provider": "sentence-transformers",
  "model": "BAAI/bge-m3",
  "device": "cpu",
  "dim": 1024,
  "loaded": true
}
```

### POST /embed_text

```powershell
curl -X POST http://127.0.0.1:8008/embed_text \
  -H "Content-Type: application/json" \
  -d '{"text": "商品图上传到页面"}'
```

返回示例：

```json
{
  "vector": [0.0234, -0.0156, ...],
  "dim": 1024,
  "model": "BAAI/bge-m3",
  "provider": "sentence-transformers"
}
```

### POST /embed_batch

```powershell
curl -X POST http://127.0.0.1:8008/embed_batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["文本1", "文本2"]}'
```

返回示例：

```json
{
  "vectors": [[0.1, 0.2, ...], [0.3, 0.4, ...]],
  "dim": 1024,
  "model": "BAAI/bge-m3",
  "provider": "sentence-transformers"
}
```

### 错误格式

所有错误统一返回：

```json
{
  "ok": false,
  "error": {
    "code": "text_too_long",
    "message": "文本长度 9000 超过限制 8000"
  }
}
```

## 配置

### config.example.yml

```yaml
server:
  host: "127.0.0.1"
  port: 8008
  log_level: "INFO"

model:
  name: "BAAI/bge-m3"
  provider: "sentence-transformers"
  device: "cpu"
  expected_dim: 1024
  normalize_embeddings: true
  max_text_length: 8000
  max_batch_size: 32
```

### 环境变量覆盖

| 环境变量 | 配置项 |
|---|---|
| `PROJECT_MEMORY_EMBED_HOST` | server.host |
| `PROJECT_MEMORY_EMBED_PORT` | server.port |
| `PROJECT_MEMORY_EMBED_MODEL` | model.name |
| `PROJECT_MEMORY_EMBED_DEVICE` | model.device |
| `PROJECT_MEMORY_EMBED_MAX_TEXT_LENGTH` | model.max_text_length |
| `PROJECT_MEMORY_EMBED_MAX_BATCH_SIZE` | model.max_batch_size |
| `PROJECT_MEMORY_EMBED_CONFIG` | 配置文件路径 |
| `HF_ENDPOINT` | HuggingFace 镜像地址（不覆盖已有值） |

## 测试

```powershell
python -m pytest tests/ -v
```

> 测试使用 mock 模型，不会真实加载 BAAI/bge-m3，运行速度很快。

## 后续 MCP 对接

在 `project-memory-mcp` 的 `server.yml` 中添加：

```yaml
embedding:
  enabled: true
  provider: "http"
  dim: 1024
  model: "BAAI/bge-m3"
  http:
    base_url: "http://127.0.0.1:8008"
    endpoint: "/embed_text"
    timeout_seconds: 30
```

## 安全提醒

- 默认只监听 `127.0.0.1`，不要部署到公网。
- 日志不记录请求原文和完整向量。
