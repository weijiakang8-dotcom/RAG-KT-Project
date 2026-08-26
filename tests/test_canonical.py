"""Canonical 数据模型测试：schema 契约、ER、枚举、synthetic 标记。"""

from __future__ import annotations

from auraderm.canonical.model import (
    ENTITIES,
    SCHEMA_VERSION,
    er_diagram_mermaid,
    get_entity,
    schema_dict,
)


def test_schema_version_and_entities():
    assert SCHEMA_VERSION == "2.0.0"
    assert set(ENTITIES) == {"customers", "appointments", "consultations",
                             "treatments", "follow_ups", "data_quality_issues", "staff"}


def test_primary_and_foreign_keys():
    for name in ["customers", "appointments", "consultations", "treatments", "follow_ups"]:
        e = get_entity(name)
        assert len(e.pk_cols()) == 1, f"{name} 应有单一主键"
    appts = get_entity("appointments")
    assert appts.fk_cols()[0].fk == "customers.customer_id"
    assert get_entity("follow_ups").fk_cols()[0].fk == "customers.customer_id"


def test_enum_values():
    c = get_entity("customers")
    consent = next(col for col in c.columns if col.name == "consent_status")
    assert consent.enum == ["granted", "withdrawn", "pending"]
    ap = get_entity("appointments")
    status = next(col for col in ap.columns if col.name == "status")
    assert set(status.enum) == {"scheduled", "arrived", "noshow", "cancelled"}


def test_privacy_friendly_fields():
    """年龄区间/价格区间替代精确值（隐私设计）。"""
    c = get_entity("customers")
    assert any(col.name == "age_group" and col.enum for col in c.columns)
    t = get_entity("treatments")
    assert any(col.name == "price_band" and col.enum for col in t.columns)
    # 主档含脱敏规则说明
    phone = next(col for col in c.columns if col.name == "phone")
    assert "掩码" in phone.mask


def test_schema_dict_and_er():
    sd = schema_dict()
    assert len(sd["entities"]) == len(ENTITIES)
    assert len(sd["relationships"]) >= 6
    md = er_diagram_mermaid()
    assert md.startswith("```mermaid")
    assert "CUSTOMERS ||--o{ APPOINTMENTS" in md


def test_quality_issues_entity():
    e = get_entity("data_quality_issues")
    names = {c.name for c in e.columns}
    assert {"issue_id", "table_name", "issue_type", "severity", "status"}.issubset(names)
