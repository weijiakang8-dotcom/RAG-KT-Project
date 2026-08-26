# API 文档（平台 v2）

> 基础地址 `http://127.0.0.1:8000`；交互式文档 `/docs`（OpenAPI）。
> v1 端点（`/api/v1/...`）保持兼容；本文档为平台 v2 主端点。全部响应 JSON；错误 `{"detail": ...}`。

## 健康与系统

| 端点 | 说明 |
| --- | --- |
| `GET /health` | 状态/版本/设备/模型/LLM 配置 |

## 数据集与 Schema

| 端点 | 说明 |
| --- | --- |
| `GET /api/datasets` | canonical 数据源列表（含 synthetic 标记、行数、schema 版本） |
| `GET /api/datasets/{id}/schema` | 实体 schema（字段/主外键/枚举/脱敏） |
| `GET /api/datasets/{id}/dictionary` | 数据字典 |

## 数据治理

| 端点 | 说明 |
| --- | --- |
| `POST /api/quality/run` | body `{entity, rule_set, phase}` → 执行治理 → run 快照 |
| `GET /api/quality/{run_id}` | run 详情（评分/维度/状态/结果） |
| `GET /api/quality/{run_id}/issues` | 问题台账（failed/warning） |
| `GET /api/quality/{run_id}/report` | Markdown 质量报告 |
| `POST /api/quality/fix` | 一键修复（确定性标准化）→ 返回各实体修复后体检结果 |

```bash
curl -X POST http://127.0.0.1:8000/api/quality/run \
  -H "Content-Type: application/json" \
  -d '{"entity": "customers", "rule_set": "clinic_canonical", "phase": "before"}'
```

## 分析指标（合成演示数据，响应含 `synthetic: true`）

| 端点 | 说明 |
| --- | --- |
| `GET /api/analytics/overview` | 总览（数据源/记录数/质量/问题/关键指标） |
| `GET /api/analytics/appointments` | 预约/到诊率/爽约率/取消率 |
| `GET /api/analytics/treatments` | 项目分布/价格区间 |
| `GET /api/analytics/followups` | 复诊率/满意度/不良反应率 |
| `GET /api/analytics/customers` | 客户统计 |
| `GET /api/analytics/lifecycle` | 客户生命周期漏斗 |
| `GET /api/analytics/conversion` | 咨询转化指标 |
| `GET /api/analytics/monthly` | 月度趋势 |
| `GET /api/analytics/quality` | 质量趋势 |

> 指标端点带 30s TTL 缓存（页面刷新不再重复查询 DuckDB）。

## 预测

| 端点 | 说明 |
| --- | --- |
| `POST /api/predict/image` | 皮肤图像 → 恶性风险概率（真实模型；503 当模型缺失） |
| `POST /api/predict/record` | 咨询记录 → 转化概率（合成演示模型，synthetic=true） |
| `POST /api/predict/batch` | 多图像批量推理 |

## 模型与解释

| 端点 | 说明 |
| --- | --- |
| `GET /api/models` | 模型列表（malignancy/conversion_demo/…） |
| `GET /api/models/{model_id}` | 模型详情（配置/数据版本） |
| `GET /api/models/{model_id}/metrics` | 评估指标 |
| `GET /api/explanations/{prediction_id}` | 预测记录 + Grad-CAM（图像预测） |
| `GET /api/model-card` | 模型卡（Markdown + 定位声明） |

## LLM 增强

| 端点 | 说明 |
| --- | --- |
| `POST /api/v1/llm/metric-question` | 指标问答（LLM 或模板降级，响应含 `source`） |
| `POST /api/v1/llm/stream` | **SSE 流式指标问答**：`data: {"chunk"|"meta"|"done"}`（React AI 助手使用） |
| `POST /api/v1/llm/explain-issue` | 数据问题解释（LLM 或模板） |

## 错误码约定

| 状态码 | 含义 |
| --- | --- |
| 400 | 请求无效（未知 entity 等） |
| 404 | 资源不存在（run/模型/预测记录） |
| 503 | 依赖未就绪（模型未训练等） |

## 测试

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_api.py tests/test_api_v2.py -q
```
