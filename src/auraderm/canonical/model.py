"""AuraDerm 医美业务 canonical 数据模型（schema v2）。

统一 6 实体模型：customers / appointments / consultations / treatments /
follow_ups / data_quality_issues。

原则：
- 全部合成数据，禁止真实患者信息；标识一律匿名化；
- 隐私友好字段（年龄区间、价格区间替代精确值）；
- 主外键关系明确，便于治理引擎做引用完整性检查；
- schema 版本号随变更递增，版本记录写入数据字典与 manifest。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "2.0.0"

# ---------------------------------------------------------------------------
# 枚举值
# ---------------------------------------------------------------------------

AGE_GROUPS = ["18-25", "26-35", "36-45", "46-55", "56+"]
GENDERS = ["female", "male", "unknown"]
CONSENT_STATUS = ["granted", "withdrawn", "pending"]
CHANNELS = ["微信", "电话", "到店", "老客转介绍", "大众点评", "小红书"]
APPOINTMENT_STATUS = ["scheduled", "arrived", "noshow", "cancelled"]
CLINICS = ["滨江店", "城西店", "旗舰店"]
DEPARTMENTS = ["激光美容", "注射美容", "皮肤科", "整形外科", "口腔美容", "毛发移植"]
APPOINTMENT_SOURCES = ["微信小程序", "电话", "到店", "第三方平台"]
CONSULT_TYPES = ["初诊", "复诊", "术后随访", "远程"]
FOCUS_AREAS = ["面部", "眼部", "鼻部", "皮肤", "毛发", "形体"]
NEED_TAGS = ["祛斑", "抗衰", "除皱", "填充", "脱毛", "瘦脸", "祛痘", "紧致"]
RISK_FLAGS = ["妊娠期", "光敏体质", "瘢痕体质", "药物过敏史", "高血压", "糖尿病"]
CONSULT_RESULTS = ["recommended", "pending", "declined", "postponed"]
BODY_AREAS = ["面部", "颈部", "手部", "躯干", "四肢"]
PRICE_BANDS = ["<1k", "1k-5k", "5k-15k", "15k+"]
TREATMENT_STATUS = ["completed", "scheduled", "cancelled", "pending"]
FOLLOWUP_RESULTS = ["recovered", "improved", "unchanged", "worsened", "unknown"]

# 项目类型（canonical 名称）→ 科室
TREATMENT_TYPES = {
    "光子嫩肤": "激光美容",
    "水光针注射": "注射美容",
    "玻尿酸填充": "注射美容",
    "肉毒素除皱": "注射美容",
    "皮秒激光": "激光美容",
    "热玛吉抗衰": "光电抗衰",
    "点阵激光": "激光美容",
    "果酸焕肤": "皮肤科",
    "小气泡清洁": "皮肤管理",
}

ISSUE_TYPES = [
    "missing", "duplicate", "pk_conflict", "fk_orphan", "type", "range",
    "outlier", "category", "date", "time_logic", "pii",
]
ISSUE_SEVERITY = ["high", "medium", "low"]
ISSUE_STATUS = ["open", "fixing", "fixed", "ignored"]


# ---------------------------------------------------------------------------
# 实体 schema 定义
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Column:
    name: str
    dtype: str  # str / int / float / date / datetime / bool
    required: bool = True
    pk: bool = False
    fk: str | None = None  # "table.column"
    enum: list[str] | None = None
    nullable_reason: str = ""
    mask: str = ""  # 脱敏规则描述


@dataclass
class Entity:
    name: str
    description: str
    columns: list[Column] = field(default_factory=list)

    def pk_cols(self) -> list[str]:
        return [c.name for c in self.columns if c.pk]

    def fk_cols(self) -> list[Column]:
        return [c for c in self.columns if c.fk]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity": self.name,
            "description": self.description,
            "columns": [
                {"name": c.name, "dtype": c.dtype, "required": c.required, "pk": c.pk,
                 "fk": c.fk, "enum": c.enum, "mask": c.mask,
                 "nullable_reason": c.nullable_reason}
                for c in self.columns
            ],
        }


ENTITIES: dict[str, Entity] = {}


def _entity(name: str, description: str, columns: list[Column]) -> Entity:
    e = Entity(name=name, description=description, columns=columns)
    ENTITIES[name] = e
    return e


_entity("customers", "客户/患者主档（匿名化）", [
    Column("customer_id", "str", pk=True, mask="匿名 ID（C 前缀顺序号）"),
    Column("age", "int", required=False, nullable_reason="未登记年龄（治理演示）"),
    Column("age_group", "str", enum=AGE_GROUPS, required=False,
           nullable_reason="由 age 派生；age 缺失时为空"),
    Column("gender", "str", enum=GENDERS),
    Column("city", "str"),
    Column("source_channel", "str", enum=CHANNELS),
    Column("first_consult_date", "date"),
    Column("consent_status", "str", enum=CONSENT_STATUS),
    Column("phone", "str", required=False, mask="治理后统一掩码 MASK_*", nullable_reason="缺失/脱敏演示"),
])

_entity("appointments", "预约记录", [
    Column("appointment_id", "str", pk=True),
    Column("customer_id", "str", fk="customers.customer_id"),
    Column("scheduled_time", "datetime"),
    Column("arrival_time", "datetime", required=False, nullable_reason="未到诊/已取消"),
    Column("status", "str", enum=APPOINTMENT_STATUS),
    Column("consultant_id", "str", fk="staff.staff_id"),
    Column("clinic", "str", enum=CLINICS),
    Column("department", "str", enum=DEPARTMENTS),
    Column("source", "str", enum=APPOINTMENT_SOURCES),
])

_entity("consultations", "咨询记录", [
    Column("consultation_id", "str", pk=True),
    Column("customer_id", "str", fk="customers.customer_id"),
    Column("appointment_id", "str", fk="appointments.appointment_id", required=False,
           nullable_reason="部分咨询无预约（到店/远程）"),
    Column("consult_date", "date"),
    Column("consult_type", "str", enum=CONSULT_TYPES),
    Column("focus_area", "str", enum=FOCUS_AREAS),
    Column("need_tags", "str", required=False, nullable_reason="未记录需求标签"),
    Column("risk_flags", "str", required=False, nullable_reason="无风险提示"),
    Column("result", "str", enum=CONSULT_RESULTS),
    Column("converted", "bool"),
])

_entity("treatments", "治疗/项目记录", [
    Column("treatment_id", "str", pk=True),
    Column("customer_id", "str", fk="customers.customer_id"),
    Column("consultation_id", "str", fk="consultations.consultation_id", required=False,
           nullable_reason="直连到店治疗无咨询记录"),
    Column("treatment_type", "str", enum=sorted(TREATMENT_TYPES)),
    Column("body_area", "str", enum=BODY_AREAS),
    Column("treatment_date", "date"),
    Column("practitioner_id", "str", fk="staff.staff_id"),
    Column("course_info", "str", required=False, nullable_reason="非疗程项目"),
    Column("price_band", "str", enum=PRICE_BANDS),
    Column("status", "str", enum=TREATMENT_STATUS),
])

_entity("follow_ups", "随访记录", [
    Column("followup_id", "str", pk=True),
    Column("customer_id", "str", fk="customers.customer_id"),
    Column("treatment_id", "str", fk="treatments.treatment_id", required=False,
           nullable_reason="未关联具体项目"),
    Column("followup_date", "date"),
    Column("revisit", "bool"),
    Column("satisfaction", "int", required=False, nullable_reason="未回访成功"),
    Column("adverse_flag", "bool"),
    Column("result_status", "str", enum=FOLLOWUP_RESULTS),
])

_entity("data_quality_issues", "数据质量问题台账（治理引擎写入）", [
    Column("issue_id", "str", pk=True),
    Column("source", "str"),
    Column("table_name", "str"),
    Column("field", "str"),
    Column("issue_type", "str", enum=ISSUE_TYPES),
    Column("severity", "str", enum=ISSUE_SEVERITY),
    Column("status", "str", enum=ISSUE_STATUS),
    Column("discovered_at", "datetime"),
    Column("fix_record", "str", required=False, nullable_reason="未修复"),
])

# staff（辅助实体：咨询师/医生）
_entity("staff", "机构人员（辅助实体）", [
    Column("staff_id", "str", pk=True),
    Column("staff_name", "str", mask="仅演示用虚构姓名"),
    Column("role", "str", enum=["consultant", "doctor", "nurse", "front_desk", "manager"]),
    Column("department", "str", enum=DEPARTMENTS),
])


def get_entity(name: str) -> Entity:
    if name not in ENTITIES:
        raise KeyError(f"未知实体: {name}（可选 {sorted(ENTITIES)}）")
    return ENTITIES[name]


def schema_dict() -> dict[str, Any]:
    """完整 schema 描述（供 /api/datasets/{id}/schema 与文档使用）。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "entities": [e.to_dict() for e in ENTITIES.values()],
        "relationships": [
            {"from": "appointments.customer_id", "to": "customers.customer_id", "type": "N:1"},
            {"from": "consultations.customer_id", "to": "customers.customer_id", "type": "N:1"},
            {"from": "consultations.appointment_id", "to": "appointments.appointment_id", "type": "N:1(可空)"},
            {"from": "treatments.customer_id", "to": "customers.customer_id", "type": "N:1"},
            {"from": "treatments.consultation_id", "to": "consultations.consultation_id", "type": "N:1(可空)"},
            {"from": "follow_ups.customer_id", "to": "customers.customer_id", "type": "N:1"},
            {"from": "follow_ups.treatment_id", "to": "treatments.treatment_id", "type": "N:1(可空)"},
            {"from": "appointments.consultant_id", "to": "staff.staff_id", "type": "N:1"},
            {"from": "treatments.practitioner_id", "to": "staff.staff_id", "type": "N:1"},
        ],
    }


def er_diagram_mermaid() -> str:
    """ER 图（mermaid erDiagram 语法，供文档使用）。"""
    lines = ["```mermaid", "erDiagram"]
    lines.append('    CUSTOMERS ||--o{ APPOINTMENTS : "1:N"')
    lines.append('    CUSTOMERS ||--o{ CONSULTATIONS : "1:N"')
    lines.append('    CUSTOMERS ||--o{ TREATMENTS : "1:N"')
    lines.append('    CUSTOMERS ||--o{ FOLLOW_UPS : "1:N"')
    lines.append('    APPOINTMENTS ||--o| CONSULTATIONS : "0..1"')
    lines.append('    CONSULTATIONS ||--o{ TREATMENTS : "0..N"')
    lines.append('    TREATMENTS ||--o{ FOLLOW_UPS : "0..N"')
    lines.append('    STAFF ||--o{ APPOINTMENTS : "consultant"')
    lines.append('    STAFF ||--o{ TREATMENTS : "practitioner"')
    lines.append('    CUSTOMERS {')
    lines.append('        string customer_id PK')
    lines.append('        string age_group')
    lines.append('        string gender')
    lines.append('        string consent_status')
    lines.append('    }')
    lines.append('    APPOINTMENTS {')
    lines.append('        string appointment_id PK')
    lines.append('        string customer_id FK')
    lines.append('        string status')
    lines.append('    }')
    lines.append('    CONSULTATIONS {')
    lines.append('        string consultation_id PK')
    lines.append('        string customer_id FK')
    lines.append('        boolean converted')
    lines.append('    }')
    lines.append('    TREATMENTS {')
    lines.append('        string treatment_id PK')
    lines.append('        string customer_id FK')
    lines.append('        string price_band')
    lines.append('    }')
    lines.append('    FOLLOW_UPS {')
    lines.append('        string followup_id PK')
    lines.append('        boolean revisit')
    lines.append('        integer satisfaction')
    lines.append('    }')
    lines.append('```')
    return "\n".join(lines)
