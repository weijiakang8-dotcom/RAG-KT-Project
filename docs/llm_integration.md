# LLM 接入配置说明（LLM Integration）

> 本文只说明**配置方式**，不包含任何密钥。密钥仅保存在本机 `.env`（已被 .gitignore 排除）。

## 1. 定位与边界

- LLM 是**可选增强**：指标问答、数据问题解释、报告摘要；
- **不参与**数据治理、指标计算、模型预测等关键路径——这些始终是确定性代码；
- 未配置 / 网络失败 / 额度不足 → 自动降级为**确定性模板**（`OfflineTemplateProvider`）；
- LLM 不输出诊断或治疗建议；输出带来源标记（`source: llm | template`）。

## 2. 架构

```
LLMProvider（抽象）
├── OfflineTemplateProvider      # 默认，确定性，零网络
└── OpenAICompatibleProvider     # 任意 OpenAI 兼容端点（OpenAI/DeepSeek/中转/本地 vLLM）
        └── LLMClient（业务封装：answer_metric_question / explain_issue / summarize）
```

## 3. 配置步骤（二选一）

### 方式 A：环境变量

```bash
export AURADERM_LLM_ENABLED=true
export AURADERM_LLM_BASE_URL=https://api.openai.com/v1     # 你的 OpenAI 兼容端点
export AURADERM_LLM_API_KEY=sk-xxxx                          # 你的密钥
export AURADERM_LLM_MODEL=gpt-5.6-sol                        # 模型名
```

### 方式 B：项目 `.env`（推荐，本地持久）

```bash
cp .env.example .env
# 编辑 .env，填写：
#   AURADERM_LLM_ENABLED=true
#   AURADERM_LLM_BASE_URL=...
#   AURADERM_LLM_API_KEY=...
#   AURADERM_LLM_MODEL=...
# 可选：AURADERM_LLM_TIMEOUT_SECONDS=30 / AURADERM_LLM_MAX_TOKENS=800
```

`.env` 已被 `.gitignore` 排除（可用 `git check-ignore .env` 确认），**不会进入版本库**。

## 4. 验证

```bash
auraderm llm-check
# 未配置：打印配置指引
# 已配置：真实调用一次并返回响应
```

界面验证：`auraderm dashboard` →「🏠 总览 → AI 助手」；API 验证：
`POST /api/v1/llm/metric-question {"question": "满意度如何？"}` → 响应含 `source: llm|template`。

## 5. 模型选择建议

- 用 `GET {base}/v1/models` 查看你的端点支持哪些模型；
- 选择依据：实测成功率与响应速度（可写脚本循环调用）；
- 本项目示例选择：`gpt-5.6-sol`（实测 3/3 成功，1.6–2.3s）；轻量备选 `gpt-5.6-luna`。

## 6. 安全提示

1. 密钥只放 `.env`，**不要写进代码/文档/聊天工具**；
2. 若使用中转代理，注意传输协议：**HTTP 明文存在被截获风险**，建议优先 HTTPS 端点；
3. 密钥曾暴露过（如聊天记录）时，建议到服务商后台**重置密钥**；
4. 上传数据仅本地处理；LLM 调用只发送聚合指标与规则文本，**不发送患者级数据**。

## 7. 能力清单

| 能力 | 入口 | 降级 |
| --- | --- | --- |
| 指标自然语言问答 | UI「AI 助手」/ `POST /api/v1/llm/metric-question` | 确定性意图匹配 + 指标值 |
| 数据问题解释 | UI「AI 助手」/ `POST /api/v1/llm/explain-issue` | 规则模板解释 |
| 经营报告摘要 | UI「AI 助手」 | 确定性要点截取 |
| 字段说明生成 | （后续可选） | 数据字典直接渲染 |
