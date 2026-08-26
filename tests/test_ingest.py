"""真实数据接入测试：解析/字段映射/落盘/来源隔离/API。"""

from __future__ import annotations

import polars as pl
import pytest

from auraderm.ingest.service import (
    apply_mapping,
    infer_schema,
    ingest_file,
    list_uploads,
    load_upload,
    parse_upload,
    suggest_mapping,
)


@pytest.fixture()
def customer_csv(tmp_path):
    """模拟医美机构导出的客户表（中文列名 + 部分脏数据）。"""
    df = pl.DataFrame({
        "客户编号": ["C001", "C002", "C003"],
        "客户姓名": ["张三", "李四", "王五"],
        "年龄": [32, None, 28],
        "性别": ["女", "男", "女"],
        "联系电话": ["13800000001", None, "13900000003"],
        "来源渠道": ["微信", "到店", "小红书"],
        "首次到店日期": ["2024-01-05", "2024/02/11", "20240301"],
    })
    p = tmp_path / "customers_export.csv"
    df.write_csv(p)
    return p


def test_parse_and_infer(customer_csv):
    df = parse_upload(customer_csv)
    assert df.height == 3
    schema = infer_schema(df)
    cols = {s["column"] for s in schema}
    assert "客户编号" in cols and "年龄" in cols
    age = next(s for s in schema if s["column"] == "年龄")
    assert age["n_missing"] == 1


def test_suggest_mapping_chinese_columns(customer_csv):
    df = parse_upload(customer_csv)
    mapping, unmapped = suggest_mapping(df, "customers")
    # 中文列名应被正确映射到 canonical 字段
    assert mapping.get("客户编号") == "customer_id"
    assert mapping.get("年龄") == "age"
    assert mapping.get("性别") == "gender"
    assert mapping.get("联系电话") == "phone"
    assert mapping.get("来源渠道") == "source_channel"
    assert mapping.get("首次到店日期") == "first_consult_date"
    # 无法映射的列（客户姓名）进入 unmapped
    assert "客户姓名" in unmapped


def test_ingest_file_and_manifest(tmp_settings, customer_csv):
    r = ingest_file(customer_csv, "customers", dataset_name="my_clinic_customers")
    assert r.synthetic is False
    assert r.source == "user.uploaded"
    assert r.rows == 3
    assert r.mapping.get("客户编号") == "customer_id"
    # 落盘与 manifest
    dest = tmp_settings.uploads_dir / "my_clinic_customers"
    assert (dest / "data.csv").exists()
    import json

    m = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    assert m["synthetic"] is False
    assert m["source"] == "user.uploaded"
    assert m["sha256"] == r.sha256
    assert "privacy_note" in m
    # 可从 uploads 列表读取
    ups = list_uploads()
    assert any(u["dataset_id"] == "my_clinic_customers" for u in ups)
    # 加载并校验
    df = load_upload("my_clinic_customers")
    assert df.height == 3


def test_ingest_apply_mapping(customer_csv):
    df = parse_upload(customer_csv)
    mapping, _ = suggest_mapping(df, "customers")
    mapped = apply_mapping(df, mapping)
    assert "customer_id" in mapped.columns
    assert "客户编号" not in mapped.columns
    assert "客户姓名" in mapped.columns  # 未映射列保留


def test_ingest_bad_entity(tmp_settings, customer_csv):
    with pytest.raises(ValueError):
        ingest_file(customer_csv, "nope")


def test_ingest_api_preview_and_confirm(tmp_settings):
    """API 层：preview 返回 schema+映射建议；confirm 落盘。"""
    from fastapi.testclient import TestClient

    from auraderm.api.app import create_app

    c = TestClient(create_app())

    csv_bytes = ("客户编号,年龄,性别,来源渠道\nC001,30,女,微信\nC002,25,男,到店\n").encode()
    r = c.post("/api/ingest/preview?entity=customers",
               files={"file": ("c.csv", csv_bytes, "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["rows"] == 2
    assert body["suggested_mapping"]["客户编号"] == "customer_id"
    assert body["entity_cn"] == "客户档案"

    r2 = c.post("/api/ingest/confirm",
                files={"file": ("c.csv", csv_bytes, "text/csv")},
                data={"entity": "customers", "dataset_name": "api_demo"})
    assert r2.status_code == 200
    d = r2.json()
    assert d["synthetic"] is False and d["source"] == "user.uploaded"
    assert d["dataset_id"] == "api_demo"
    # 列表端点
    r3 = c.get("/api/ingest/datasets")
    assert any(u["dataset_id"] == "api_demo" for u in r3.json())


def test_upload_separate_from_synthetic(tmp_settings, customer_csv):
    """上传数据与合成数据严格隔离（不同目录、不同来源标记）。"""
    ingest_file(customer_csv, "customers", dataset_name="iso_test")
    assert (tmp_settings.uploads_dir / "iso_test").exists()
    # 上传数据落在 uploads/，不在 synthetic/ 下
    assert not (tmp_settings.synthetic_dir / "raw" / "iso_test.csv").exists()
    ups = list_uploads()
    m = next(u for u in ups if u["dataset_id"] == "iso_test")
    assert m["synthetic"] is False
    assert m["source"] == "user.uploaded"
