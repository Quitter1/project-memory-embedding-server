"""检查 embedding server 健康状态和 embedding 功能。"""

import argparse
import json
import time
import math
import sys
import urllib.request


def check_health(base_url: str) -> dict:
    url = f"{base_url}/health"
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read())


def check_embed_text(base_url: str, text: str) -> dict:
    url = f"{base_url}/embed_text"
    data = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read())
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    body["_elapsed_ms"] = elapsed_ms
    return body


def l2_norm(vector: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


def main():
    parser = argparse.ArgumentParser(description="检查 embedding server 状态")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8008",
        help="服务地址 (默认: http://127.0.0.1:8008)",
    )
    parser.add_argument(
        "--text",
        default="你好世界",
        help="测试文本 (默认: 你好世界)",
    )
    args = parser.parse_args()

    # 1. 健康检查
    try:
        h = check_health(args.base_url)
        print(f"health: {'ok' if h.get('ok') else 'FAIL'}")
        if h.get("ok"):
            print(f"model: {h.get('model')}")
            print(f"provider: {h.get('provider')}")
            print(f"dim: {h.get('dim')}")
        else:
            print(f"error: {h.get('error')}")
            sys.exit(1)
    except Exception as e:
        print(f"health: FAIL ({e})")
        sys.exit(1)

    # 2. embedding 测试
    try:
        result = check_embed_text(args.base_url, args.text)
        vector = result.get("vector", [])
        dim = result.get("dim", 0)
        norm = l2_norm(vector)
        elapsed_ms = result.get("_elapsed_ms", 0)

        print("embed_text: ok")
        print(f"vector_dim: {dim}")
        print(f"norm: {norm:.4f}")
        print(f"elapsed_ms: {elapsed_ms}")
        print(f"first_5: {vector[:5]}")
    except Exception as e:
        print(f"embed_text: FAIL ({e})")
        sys.exit(1)


if __name__ == "__main__":
    main()
