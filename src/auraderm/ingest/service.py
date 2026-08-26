"""真实数据接入：解析 → schema 推断 → canonical 字段映射 → 落盘（用户上传数据）。

边界与合规：
- 上传数据标记 `source=user.uploaded, synthetic=false`，与合成演示数据严格隔离；
- 数据仅保存在本地 `data/uploads/`，不进 git、不发送任何外部服务；
- 上传前 UI/API 明确提示脱敏责任（平台不强制上传匿名数据，但建议脱敏）；
- 映射成功后可运行"数据体检"（质量检查）；业务指标演示仍基于合成 canonical 数据（诚实标注）。
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from auraderm.config import get_settings
from auraderm.data.versioning import sha256_file
from auraderm.governance.audit import record

logger = logging.getLogger(__name__)

# 业务类型（实体）→ 中文名
ENTITY_CN = {
    "customers": "客户档案", "appointments": "预约记录", "consultations": "咨询记录",
    "treatments": "治疗项目", "follow_ups": "随访记录",
}

# canonical 字段 → 常见列名（含中文业务叫法），用于自动映射
FIELD_ALIASES: dict[str, dict[str, list[str]]] = {
    "customers": {
        "customer_id": ["customer_id", "客户编号", "客户id", "客户ID", "client_id", "会员编号"],
        "age": ["age", "年龄"],
        "gender": ["gender", "性别"],
        "city": ["city", "城市", "地区", "所在城市"],
        "source_channel": ["source_channel", "来源渠道", "渠道", "客户来源", "获客渠道"],
        "first_consult_date": ["first_consult_date", "首次咨询日期", "首次到店日期", "到店日期", "建档日期"],
        "consent_status": ["consent_status", "同意状态", "隐私同意", "授权状态"],
        "phone": ["phone", "电话", "手机", "手机号", "联系电话"],
    },
    "appointments": {
        "appointment_id": ["appointment_id", "预约编号", "预约id", "预约ID"],
        "customer_id": ["customer_id", "客户编号", "客户id", "客户ID", "client_id", "会员编号"],
        "scheduled_time": ["scheduled_time", "预约时间", "预约日期", "scheduled"],
        "arrival_time": ["arrival_time", "到诊时间", "到店时间", "arrival"],
        "status": ["status", "预约状态", "状态"],
        "clinic": ["clinic", "门店", "分院", "院区"],
        "department": ["department", "科室", "部门"],
        "source": ["source", "预约来源", "来源"],
    },
    "consultations": {
        "consultation_id": ["consultation_id", "咨询编号", "咨询id", "咨询ID"],
        "customer_id": ["customer_id", "客户编号", "客户id", "客户ID", "client_id", "会员编号"],
        "consult_date": ["consult_date", "咨询日期", "咨询时间"],
        "consult_type": ["consult_type", "咨询类型"],
        "focus_area": ["focus_area", "关注部位", "部位"],
        "need_tags": ["need_tags", "需求标签", "需求", "项目需求"],
        "risk_flags": ["risk_flags", "风险提示", "风险标记", "禁忌"],
        "result": ["result", "咨询结果", "结果"],
        "converted": ["converted", "是否成交", "是否转化", "成交", "转化"],
    },
    "treatments": {
        "treatment_id": ["treatment_id", "项目编号", "治疗编号", "订单编号"],
        "customer_id": ["customer_id", "客户编号", "客户id", "客户ID", "client_id", "会员编号"],
        "treatment_type": ["treatment_type", "项目类型", "项目名称", "治疗项目", "项目"],
        "body_area": ["body_area", "治疗部位", "部位"],
        "treatment_date": ["treatment_date", "治疗日期", "项目日期", "消费日期"],
        "practitioner_id": ["practitioner_id", "操作人员", "医生", "医生编号", "操作医生"],
        "price_band": ["price_band", "价格区间", "价格", "金额区间"],
        "status": ["status", "项目状态", "状态"],
    },
    "follow_ups": {
        "followup_id": ["followup_id", "随访编号", "回访编号", "随访id"],
        "customer_id": ["customer_id", "客户编号", "客户id", "客户ID", "client_id", "会员编号"],
        "followup_date": ["followup_date", "随访日期", "回访日期", "随访时间"],
        "revisit": ["revisit", "是否复诊", "复诊", "是否再次到店"],
        "satisfaction": ["satisfaction", "满意度", "评分"],
        "adverse_flag": ["adverse_flag", "不良反应", "不良反应标记", "并发症标记"],
        "result_status": ["result_status", "结果状态", "恢复情况", "结果"],
    },
}

# 值级校验：某列的值若命中这些集合，则判定为该 canonical 字段（提高映射准确率）
VALUE_HINTS = {
    "gender": {"female", "male", "女", "男", "未知", "F", "M", "0", "1"},
    "converted": {"true", "false", "是", "否", "1", "0", "y", "n", "成交", "未成交"},
    "revisit": {"true", "false", "是", "否", "1", "0", "y", "n"},
    "satisfaction": {"1", "2", "3", "4", "5"},
}


@dataclass
class IngestResult:
    dataset_id: str
    entity: str
    entity_cn: str
    source: str = "user.uploaded"
    synthetic: bool = False
    rows: int = 0
    columns: list[str] = field(default_factory=list)
    mapping: dict[str, str] = field(default_factory=dict)  # 上传列 → canonical 字段
    unmapped: list[str] = field(default_factory=list)
    path: str = ""
    sha256: str = ""
    uploaded_at: str = ""

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def _norm(name: str) -> str:
    """列名规范化：去空白/下划线/中划线/括号，转小写。"""
    return re.sub(r"[\s\-_/（）()·:：]+", "", str(name)).lower()


def parse_upload(path: Path) -> pl.DataFrame:
    """按扩展名解析上传文件（csv/xlsx/json/parquet）。"""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pl.read_csv(path)
    if suffix == ".xlsx":
        import pandas as pd

        return pl.from_pandas(pd.read_excel(path))
    if suffix == ".json":
        import pandas as pd

        return pl.from_pandas(pd.read_json(path))
    if suffix == ".parquet":
        return pl.read_parquet(path)
    raise ValueError(f"不支持的文件类型: {suffix}（支持 csv/xlsx/json/parquet）")


def infer_schema(df: pl.DataFrame) -> list[dict]:
    """列级 schema 推断：类型/缺失/唯一值/示例。"""
    out = []
    for col in df.columns:
        s = df[col]
        nunique = s.n_unique()
        out.append({
            "column": col,
            "dtype": str(s.dtype),
            "n_missing": int(s.null_count()),
            "n_unique": int(nunique),
            "example": [str(v) for v in s.drop_nulls().head(3).to_list()],
        })
    return out


def suggest_mapping(df: pl.DataFrame, entity: str) -> tuple[dict[str, str], list[str]]:
    """基于列名别名 + 值特征推断 上传列 → canonical 字段 映射。"""
    aliases = FIELD_ALIASES.get(entity, {})
    # canonical 字段 → 规范化别名集
    canon_norm = {field_: {_norm(a) for a in aliases_} for field_, aliases_ in aliases.items()}
    mapping: dict[str, str] = {}
    used: set[str] = set()
    # 第一轮：精确别名匹配
    for col in df.columns:
        key = _norm(col)
        for field_, norms in canon_norm.items():
            if field_ in used:
                continue
            if key in norms:
                mapping[col] = field_
                used.add(field_)
                break
    # 第二轮：值特征匹配（未映射列）
    for col in df.columns:
        if col in mapping:
            continue
        s = df[col]
        if s.null_count() == len(df):
            continue
        sample = {str(v).strip().lower() for v in s.drop_nulls().head(50).to_list()}
        for field_, hints in VALUE_HINTS.items():
            if field_ in used:
                continue
            hit = len(sample & hints)
            if hit >= 1 and hit / max(1, len(sample)) >= 0.5:
                mapping[col] = field_
                used.add(field_)
                break
    unmapped = [c for c in df.columns if c not in mapping]
    return mapping, unmapped


def apply_mapping(df: pl.DataFrame, mapping: dict[str, str]) -> pl.DataFrame:
    """按映射重命名（上传列 → canonical 字段），未映射列保留原名。"""
    rename = {src: dst for src, dst in mapping.items() if src in df.columns and dst != src}
    return df.rename(rename)


def ingest_file(path: Path, entity: str, mapping: dict[str, str] | None = None,
                dataset_name: str | None = None, **kw) -> IngestResult:
    """接入一个真实数据文件。

    mapping 可选：None 时自动推断；否则使用给定映射。
    落盘：data/uploads/{dataset_id}/（data.csv + manifest.json）。
    """
    if entity not in ENTITY_CN:
        raise ValueError(f"未知业务类型: {entity}（可选 {list(ENTITY_CN)}）")
    s = get_settings()
    df = parse_upload(path)
    if df.is_empty():
        raise ValueError("文件为空")
    auto_mapping, unmapped = suggest_mapping(df, entity)
    final_mapping = mapping or auto_mapping
    if not final_mapping:
        raise ValueError("无法推断任何字段映射，请手动指定 --map 列=字段")

    dataset_id = dataset_name or f"{entity}_{int(time.time())}"
    dest_dir = s.uploads_dir / dataset_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    data_path = dest_dir / "data.csv"
    df.write_csv(data_path)
    result = IngestResult(
        dataset_id=dataset_id,
        entity=entity,
        entity_cn=ENTITY_CN[entity],
        rows=len(df),
        columns=list(df.columns),
        mapping=final_mapping,
        unmapped=unmapped,
        path=str(data_path),
        sha256=sha256_file(data_path),
        uploaded_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    manifest = {
        "synthetic": False,
        "source": "user.uploaded",
        "dataset_id": dataset_id,
        "entity": entity,
        "entity_cn": result.entity_cn,
        "rows": result.rows,
        "columns": result.columns,
        "mapping": final_mapping,
        "unmapped_columns": unmapped,
        "auto_mapping_suggested": auto_mapping,
        "sha256": result.sha256,
        "uploaded_at": result.uploaded_at,
        "privacy_note": "上传数据仅保存在本地 data/uploads/，不进入 git，不发送任何外部服务；"
                        "建议上传前完成脱敏。",
    }
    (dest_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    record("ingest", f"user.uploaded.{entity}", version=dataset_id,
           input_sha=result.sha256, note=f"rows={result.rows}, mapped={len(final_mapping)}",
           config={"dataset_id": dataset_id, "mapping": final_mapping})
    logger.info("数据接入完成：%s（%d 行，映射 %d 字段）", dataset_id, result.rows, len(final_mapping))
    return result


def list_uploads() -> list[dict]:
    """列出全部用户上传数据集。"""
    s = get_settings()
    out = []
    if not s.uploads_dir.exists():
        return out
    for d in sorted(s.uploads_dir.iterdir()):
        mp = d / "manifest.json"
        if d.is_dir() and mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            out.append(m)
    return out


def load_upload(dataset_id: str, mapped: bool = True) -> pl.DataFrame:
    """加载上传数据集（校验 sha256）。

    mapped=True（默认）：应用 manifest 映射重命名为 canonical 字段
    （未映射列保留原名），供体检/治理/字典直接使用；
    mapped=False：返回原始列名。
    """
    s = get_settings()
    d = s.uploads_dir / dataset_id
    mp = d / "manifest.json"
    if not (d.exists() and mp.exists()):
        raise FileNotFoundError(f"上传数据集不存在: {dataset_id}")
    m = json.loads(mp.read_text(encoding="utf-8"))
    data = pl.read_csv(d / "data.csv")
    if sha256_file(d / "data.csv") != m.get("sha256"):
        logger.warning("上传数据 sha256 校验不一致：%s", dataset_id)
    if mapped:
        data = apply_mapping(data, m.get("mapping", {}))
    return data
