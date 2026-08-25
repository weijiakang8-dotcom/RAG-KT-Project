# API 文档

基础地址：`http://127.0.0.1:8000`；交互式文档：`http://127.0.0.1:8000/docs`（FastAPI/OpenAPI）。

启动：`.venv/bin/python -m auraderm.cli serve`（默认 127.0.0.1:8000）。

所有响应为 JSON；错误返回 `{"detail": ...}`。

## 健康检查

```
GET /health
```
```json
{"status": "ok", "version": "0.1.0", "device": "mps",
 "datasets_registered": 3, "model_ready": true, "llm_enabled": false,
 "synthetic_present": true}
```

## 数据集与版本

```
GET /api/v1/datasets
```
返回已登记数据集版本、许可证、文件数、体积与完整性状态。

## 数据质量

```
GET /api/v1/quality/{dataset}/latest     # 最新质量报告（含总分与维度分）
GET /api/v1/quality/{dataset}/history    # 质量历史（趋势用）
```

## 数据字典

```
GET /api/v1/dictionary/{dataset}         # 列级字典（dermamnist_c / fitzpatrick17k / upload_*）
```

## 分析指标（合成演示数据，`synthetic: true`）

```
GET /api/v1/metrics/patient
GET /api/v1/metrics/procedure
GET /api/v1/metrics/satisfaction
GET /api/v1/metrics/conversion
GET /api/v1/metrics/monthly
GET /api/v1/metrics/quality
```

## 预测（真实模型）

```
POST /api/v1/predict        # multipart/form-data, 字段 file: 图像文件(jpg/png)
```
```json
{
  "probability": 0.87, "label": "malignant", "risk_level": "high",
  "binary": true, "model_id": "malignancy/20260825-…",
  "model_version": "corrected",
  "suggestion": "建议皮肤科会诊",
  "disclaimer": "本预测仅为内部风险初筛辅助，不构成医学诊断或治疗建议；结果需由具备资质的专业人员复核。",
  "input_image": "lesion.png"
}
```

## 可解释性

```
POST /api/v1/explain       # multipart/form-data, 字段 file: 图像文件
```
返回 Grad-CAM 热力图 PNG 的 base64 与免责声明（仅模型审计用途）。

## LLM 增强（可降级，缺 key/失败时返回 template）

```
POST /api/v1/llm/metric-question   {"question": "客户总数是多少？"}
POST /api/v1/llm/explain-issue     {"dataset": "clinic_operations", "rule_id": "pii_notes"}
```
响应含 `source: "llm" | "template"` 与免责声明；**确定性核心路径不依赖 LLM**。

## 实验登记

```
GET /api/v1/experiments     # 全部实验 run（含配置、数据版本、summary）
GET /api/v1/audit           # 处理审计/血缘日志
```

## 错误码约定

| 状态码 | 含义 |
| --- | --- |
| 400 | 请求无效（如图像无法解析） |
| 404 | 资源不存在（无质量报告/字典/规则） |
| 503 | 依赖未就绪（未训练模型等） |

## 测试

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_api.py -q
```
