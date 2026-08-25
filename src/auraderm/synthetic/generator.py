"""合成医美机构数据生成器（演示专用，禁止用于模型训练/评估）。

生成的是一家虚构连锁机构"晨曦医美（Aura Clinic）"的多部门经营数据，
并注入真实世界中常见的数据质量问题（缺失/重复/类型/范围/异常值/类别变体/
日期格式混乱/PII），用于：数据接入演示、治理规则演示、质量报告、角色化工作台、
UI 测试与 CI。

合规声明：
- 所有表均在 `synthetic=true` 下生成，任何输出必须保留该标记；
- 不包含任何真实患者信息；姓名/电话为随机生成；
- 业务指标（满意度、转化、收入）均为演示数据，不代表真实机构；
- 生成器固定随机种子，输出可完全复现。
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import polars as pl

from auraderm.config import get_settings

SYNTHETIC_VERSION = "1.0.0"

SURNAMES = ["王", "李", "张", "刘", "陈", "杨", "赵", "黄", "周", "吴", "徐", "孙", "马", "朱", "胡", "郭"]
GIVEN_M = ["伟", "强", "磊", "军", "洋", "勇", "杰", "涛", "明", "超", "斌", "宇"]
GIVEN_F = ["芳", "娜", "敏", "静", "丽", "婷", "燕", "玲", "欣", "洁", "颖", "雪"]
CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都", "南京", "武汉", "西安", "苏州"]
CHANNELS = ["微信", "电话", "到店", "老客转介绍", "大众点评", "小红书"]
PURPOSES = ["皮肤检测", "激光祛斑咨询", "水光针咨询", "脱毛咨询", "除皱注射咨询", "双眼皮咨询", "皮肤管理", "抗衰方案"]

# 项目名称变体（规范化演示）：raw 变体 -> 规范名
PROCEDURE_ALIASES = {
    "光子嫩肤": "光子嫩肤",
    "光子": "光子嫩肤",
    "光子嫩肤IPL": "光子嫩肤",
    "IPL光子嫩肤": "光子嫩肤",
    "水光针": "水光针注射",
    "水光": "水光针注射",
    "水光针注射": "水光针注射",
    "玻尿酸填充": "玻尿酸填充",
    "玻尿酸": "玻尿酸填充",
    "肉毒素除皱": "肉毒素除皱",
    "除皱针": "肉毒素除皱",
    "皮秒激光": "皮秒激光",
    "皮秒": "皮秒激光",
    "热玛吉": "热玛吉抗衰",
    "热玛吉抗衰": "热玛吉抗衰",
    "点阵激光": "点阵激光",
    "果酸焕肤": "果酸焕肤",
    "果酸": "果酸焕肤",
    "小气泡清洁": "小气泡清洁",
}
PROCEDURE_CATEGORY = {
    "光子嫩肤": "激光美容", "水光针注射": "注射美容", "玻尿酸填充": "注射美容",
    "肉毒素除皱": "注射美容", "皮秒激光": "激光美容", "热玛吉抗衰": "光电抗衰",
    "点阵激光": "激光美容", "果酸焕肤": "皮肤科", "小气泡清洁": "皮肤管理",
}
DEPARTMENTS = ["激光美容", "注射美容", "皮肤科", "整形外科", "口腔美容", "毛发移植"]
DOCTOR_NAMES = ["林医生", "陈医生", "刘医生", "赵医生", "黄医生", "周医生", "吴医生", "郑医生"]
CONSULTANT_NAMES = ["小张", "小李", "小陈", "小王", "小刘", "小赵", "小黄", "小周"]
ROLES = ["consultant", "doctor", "nurse", "front_desk", "manager"]


class InjectionConfig:
    """数据质量问题注入配置（全部可控，默认演示档）。"""

    def __init__(self, **kw) -> None:  # noqa: ANN003
        self.missing_phone_rate = kw.get("missing_phone_rate", 0.04)
        self.missing_age_rate = kw.get("missing_age_rate", 0.06)
        self.dup_patient_n = kw.get("dup_patient_n", 5)
        self.pii_rate = kw.get("pii_rate", 0.05)
        self.outlier_price_n = kw.get("outlier_price_n", 4)
        self.outlier_satisfaction_n = kw.get("outlier_satisfaction_n", 3)
        self.date_mix_rate = kw.get("date_mix_rate", 0.15)
        self.price_string_rate = kw.get("price_string_rate", 0.08)
        self.variant_rate = kw.get("variant_rate", 0.30)
        self.bad_columns = kw.get("bad_columns", True)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _fake_phone(rng: random.Random) -> str:
    return f"1{rng.choice('3456789')}{rng.randint(100000000, 999999999)}"


def _fake_name(rng: random.Random, gender: str) -> str:
    given = GIVEN_M if gender == "male" else GIVEN_F
    return rng.choice(SURNAMES) + rng.choice(given) + (rng.choice(given) if rng.random() < 0.3 else "")


def _date(rng: random.Random, start_year: int = 2023, end_year: int = 2025) -> tuple[int, int, int]:
    y = rng.randint(start_year, end_year)
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    return y, m, d


def _iso(rng: random.Random) -> str:
    y, m, d = _date(rng)
    return f"{y:04d}-{m:02d}-{d:02d}"


def _mixed_date(rng: random.Random) -> str:
    """随机输出一种常见的不规范日期格式。"""
    y, m, d = _date(rng)
    style = rng.randint(0, 3)
    if style == 0:
        return f"{y}/{m}/{d}"
    if style == 1:
        return f"{y}{m:02d}{d:02d}"
    if style == 2:
        return f"{y}年{m}月{d}日"
    return f"{y}-{m}-{d}"


def generate_clinic_dataset(seed: int = 42, n_patients: int = 800, n_procedures: int = 2000,
                            injection: InjectionConfig | None = None) -> dict[str, pl.DataFrame]:
    """生成整套演示表（确定性）。返回 {table_name: DataFrame}。"""
    rng = random.Random(seed)
    inj = injection or InjectionConfig()

    # ---- patients（原始：混合日期、缺失、重复、PII、驼峰列名） ----
    patients: list[dict] = []
    for i in range(1, n_patients + 1):
        gender = "male" if rng.random() < 0.22 else "female"  # 医美客户以女性为主
        age = rng.randint(18, 65)
        if rng.random() < inj.missing_age_rate:
            age = None
        phone = _fake_phone(rng) if rng.random() >= inj.missing_phone_rate else None
        patients.append({
            "patient_id": f"P{i:05d}",
            "patientName": _fake_name(rng, gender),  # 驼峰列名（命名检查演示）
            "gender": gender,
            "age": age,
            "city": rng.choice(CITIES),
            "phone": phone,
            "first_visit_date": _mixed_date(rng) if rng.random() < inj.date_mix_rate else _iso(rng),
            "source_channel": rng.choice(CHANNELS),
            "notes": "",
        })
    # 注入 PII 到 notes
    for _ in range(int(n_patients * inj.pii_rate)):
        row = rng.choice(patients)
        row["notes"] += f"联系方式 {_fake_phone(rng)}，请回访"
    # 注入重复患者
    for _ in range(inj.dup_patient_n):
        src = rng.choice(patients)
        patients.append({**src, "patient_id": src["patient_id"], "notes": src["notes"] + "（疑似重复）"})
    # 驼峰列名保留用于命名检查；治理后统一为 snake_case
    df_patients = pl.DataFrame(patients)

    # ---- consultations ----
    consults: list[dict] = []
    for i in range(1, n_patients * 2 + 1):
        converted = rng.random() < 0.42
        consults.append({
            "consult_id": f"C{i:06d}",
            "patient_id": f"P{rng.randint(1, n_patients):05d}",
            "consult_date": _mixed_date(rng) if rng.random() < inj.date_mix_rate else _iso(rng),
            "channel": rng.choice(CHANNELS),
            "consultant_id": rng.choice(CONSULTANT_NAMES),
            "purpose": rng.choice(PURPOSES),
            "converted": converted,
        })
    df_consults = pl.DataFrame(consults)

    # ---- procedures ----
    procs: list[dict] = []
    canonical_names = sorted(set(PROCEDURE_ALIASES.values()))
    for i in range(1, n_procedures + 1):
        canonical = rng.choice(canonical_names)
        aliases_for = [k for k, v in PROCEDURE_ALIASES.items() if v == canonical]
        raw_name = rng.choice(aliases_for) if rng.random() < inj.variant_rate else canonical
        price = int(rng.uniform(800, 30000))
        if rng.random() < inj.price_string_rate:
            price = f"{price:,}元"  # 字符串金额（类型检查演示）
        if rng.random() < inj.outlier_price_n / n_procedures:
            price = 9999999  # 异常值
        days = rng.randint(0, 60)
        y, m, d = _date(rng)
        from datetime import date, timedelta

        proc_date = date(y, m, d) + timedelta(days=days)
        procs.append({
            "procedure_id": f"PR{i:06d}",
            "patient_id": f"P{rng.randint(1, n_patients):05d}",
            "consult_id": f"C{rng.randint(1, n_patients * 2):06d}",
            "procedure_name": raw_name,
            "category": PROCEDURE_CATEGORY[canonical],
            "department": rng.choice(DEPARTMENTS),
            "price": price,
            "duration_min": rng.randint(20, 180),
            "doctor_id": rng.choice(DOCTOR_NAMES),
            "status": rng.choices(["completed", "scheduled", "cancelled", "pending"],
                                  weights=[0.75, 0.1, 0.1, 0.05])[0],
            "procedure_date": proc_date.isoformat(),
        })
    df_procs = pl.DataFrame(procs)

    # ---- followups ----
    fu: list[dict] = []
    for i in range(1, n_procedures):
        if rng.random() < 0.55:
            continue
        satisfaction = rng.choices([5, 4, 3, 2, 1], weights=[0.45, 0.3, 0.15, 0.07, 0.03])[0]
        if rng.random() < inj.outlier_satisfaction_n / n_procedures:
            satisfaction = 9  # 范围外
        comment = ""
        if rng.random() < inj.pii_rate:
            comment = f"满意，电话 {_fake_phone(rng)} 回访"
        fu.append({
            "followup_id": f"F{i:06d}",
            "patient_id": f"P{rng.randint(1, n_patients):05d}",
            "procedure_id": f"PR{rng.randint(1, n_procedures):06d}",
            "days_after": rng.randint(1, 180),
            "satisfaction": satisfaction,
            "complaint": rng.random() < 0.04,
            "comment": comment,
        })
    df_fu = pl.DataFrame(fu)

    # ---- 汇总经营表（治理后视图的演示源）：每日营收 ----
    daily: list[dict] = []
    for i in range(1, 300):
        y, m, d = _date(rng, 2024, 2025)
        daily.append({
            "record_date": f"{y:04d}-{m:02d}-{d:02d}",
            "amount": rng.randint(20, 120) * 1000,
            "department": rng.choice(DEPARTMENTS),
            "record_id": i,
            "patient_id": f"P{rng.randint(1, n_patients):05d}",
        })
    df_daily = pl.DataFrame(daily)

    return {
        "patients": df_patients,
        "consultations": df_consults,
        "procedures": df_procs,
        "followups": df_fu,
        "daily_operations": df_daily,
    }


def write_clinic_dataset(seed: int = 42, n_patients: int = 800, n_procedures: int = 2000,
                         injection: InjectionConfig | None = None) -> dict[str, Path]:
    """生成并落盘到 data/synthetic/raw/，写入 manifest（synthetic=true，含种子与注入配置）。"""
    s = get_settings()
    out_dir = s.synthetic_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    inj = injection or InjectionConfig()
    tables = generate_clinic_dataset(seed=seed, n_patients=n_patients, n_procedures=n_procedures,
                                     injection=inj)
    paths: dict[str, Path] = {}
    for name, df in tables.items():
        p = out_dir / f"{name}.csv"
        df.write_csv(p)
        paths[name] = p

    manifest = {
        "synthetic": True,
        "version": SYNTHETIC_VERSION,
        "seed": seed,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tables": {k: {"rows": len(v), "path": str(p)} for k, v, p in
                   ((k, v, paths[k]) for k, v in tables.items())},
        "injection": inj.to_dict(),
        "disclaimer": "本数据为虚构演示数据，不包含任何真实患者信息；"
                      "业务指标不代表任何真实机构；禁止用于模型训练与评估。",
    }
    mpath = s.synthetic_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths


def generate_synthetic_images(n: int = 64, size: int = 28, classes: int = 2, seed: int = 7
                              ) -> tuple[object, object]:
    """生成可学习的最小合成图像集（CI/smoke 用，不入库）。

    类 0：纯噪声；类 1：噪声 + 高亮斑块。确定性。返回 (images, labels)。
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    images = np.zeros((n, size, size, 3), dtype=np.uint8)
    labels = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        labels[i] = i % classes
        base = rng.integers(0, 60, (size, size, 3), dtype=np.uint8)
        if labels[i] == 1:
            r0, c0 = rng.integers(0, size - 6, 2)
            base[r0:r0 + 6, c0:c0 + 6] = rng.integers(180, 255, (6, 6, 3), dtype=np.uint8)
        images[i] = base
    return images, labels
