# 可观测性（Observability）

## Langfuse：本地服务已部署（真实运行）
- Docker Compose 启动（`~/auraderm-runtime/langfuse/docker-compose.yml`）：
  web 127.0.0.1:3010 / postgres 5434 / redis 6380 / clickhouse / minio / worker；
- 端口避开本机已有服务（5432/6379/3000 被占用，未冲突）；
- **凭据未配置**（AURADERM_LANGFUSE_PUBLIC_KEY/SECRET_KEY）：SDK 自动降级本地 tracing——
  不声称"已完成 Langfuse 数据接入"；配置凭据后自动切换（代码已就绪）。

## 本地 tracing（默认生效，append-only JSONL）
- 路径：`data/governed/traces.jsonl`；
- 统一 schema：trace_id / kind（agent|rag|llm|api）/ session_id / spans[] / duration_ms /
  provider / model / fallback / summary；
- 接入点：Agent 执行（每个工具调用一个 span）、RAG 问答；
- 查询：`GET /api/observability/traces`、`GET /api/observability/summary`。

## 验证
一次 Agent 执行 → 一个 trace_id → 多个 span → 结果摘要 → JSONL 落盘（实测通过）。
