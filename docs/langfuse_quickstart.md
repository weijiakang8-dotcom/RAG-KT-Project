# Langfuse 数据接入快速指南（本地实例已运行）

## 现状：已接入（真实写入验证通过）
- Langfuse 本地服务运行中：http://127.0.0.1:3010（6 容器健康，端口避开本机已有服务）；
- 凭据已配置（.env，gitignored）；Agent/RAG/LLM trace 真实写入 Langfuse（ClickHouse
  `events_core` 实测可见：trace 3c28c51a… 含 customer_profile/satisfaction spans）；
- 未配置凭据的环境自动降级本地 JSONL tracing（行为不变）。

## 2 分钟接入步骤
1. 浏览器打开 http://127.0.0.1:3010，注册账号（任意邮箱）并登录；
2. 创建 Project（如 `auraderm-demo`）；
3. Project Settings → API Keys → 复制 `pk-...`（public）与 `sk-...`（secret）；
4. 配置（任选其一）：
   ```bash
   export AURADERM_LANGFUSE_PUBLIC_KEY=pk-xxx
   export AURADERM_LANGFUSE_SECRET_KEY=sk-xxx
   export AURADERM_LANGFUSE_HOST=http://127.0.0.1:3010
   # 或写入项目 .env（gitignored）
   ```
5. 验证（一键）：`bash scripts/langfuse_verify.sh`
6. 之后 Agent/RAG/LLM 的 trace 自动写入 Langfuse（Traces 页可见 span/耗时/token/fallback 标记）。

## 说明
- 凭据仅存本机 .env / 环境变量，不进 git；
- 未配置时平台行为不变（本地 JSONL tracing 双通道），不会报错。
