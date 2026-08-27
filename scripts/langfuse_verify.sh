#!/usr/bin/env bash
# Langfuse 接入一键验证：配置凭据后运行，验证真实写入 Langfuse（本地 3010）。
# 前置：浏览器完成一次注册并创建 project（见 docs/langfuse_quickstart.md），
#       将 public/secret key 写入环境变量。
set -euo pipefail

PUB="${AURADERM_LANGFUSE_PUBLIC_KEY:-}"
SEC="${AURADERM_LANGFUSE_SECRET_KEY:-}"
HOST="${AURADERM_LANGFUSE_HOST:-http://127.0.0.1:3010}"

if [ -z "$PUB" ] || [ -z "$SEC" ]; then
  echo "✘ 未配置 Langfuse 凭据。操作步骤："
  echo "  1) 浏览器打开 $HOST，注册账号并登录；"
  echo "  2) 创建 Project（如 auraderm-demo）；"
  echo "  3) Project Settings → API Keys 复制 public/secret key；"
  echo "  4) export AURADERM_LANGFUSE_PUBLIC_KEY=... AURADERM_LANGFUSE_SECRET_KEY=..."
  echo "     或写入项目 .env（gitignored）。"
  exit 1
fi

echo "==> 验证 Langfuse 连通（$HOST）..."
curl -sf -o /dev/null "$HOST" && echo "✓ Langfuse web 可达"

echo "==> 写入一条真实 trace..."
AURADERM_LANGFUSE_PUBLIC_KEY="$PUB" AURADERM_LANGFUSE_SECRET_KEY="$SEC" \
  AURADERM_LANGFUSE_HOST="$HOST" \
  PYTHONPATH="$(dirname "$0")/../src" \
  "$(dirname "$0")/../.venv/bin/python" - <<'PY'
import os, json
os.environ.setdefault("AURADERM_LANGFUSE_PUBLIC_KEY", os.environ["AURADERM_LANGFUSE_PUBLIC_KEY"])
os.environ.setdefault("AURADERM_LANGFUSE_SECRET_KEY", os.environ["AURADERM_LANGFUSE_SECRET_KEY"])
os.environ.setdefault("AURADERM_LANGFUSE_HOST", "http://127.0.0.1:3010")
from auraderm.observability.langfuse_client import record_trace, is_langfuse
print("Langfuse 启用:", is_langfuse())
record_trace("llm", session_id="langfuse-verify",
             spans=[{"name": "chat", "ok": True, "latency_ms": 12.5,
                     "meta": {"model": "qwen25-0.5b-4bit"}}],
             summary="Langfuse 接入验证", fallback=False,
             meta={"provider": "mlx"})
print("✓ trace 已写入（Langfuse UI 的 Traces 页可见）")
PY
