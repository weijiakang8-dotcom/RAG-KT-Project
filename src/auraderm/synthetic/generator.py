"""合成医美机构数据生成器 v2（canonical schema 版本）。

生成虚构连锁机构"晨曦医美（Aura Clinic）"的 canonical 业务表，并注入真实世界中
常见的数据质量问题（缺失/重复/主键冲突/外键孤儿/类型/枚举/日期/时间逻辑/异常值/PII），
用于：数据接入演示、治理规则演示、质量报告、业务指标、角色化工作台、UI 测试与 CI。

合规声明：
- 所有表均在 `synthetic=true` 下生成，任何输出必须保留该标记；
- 不包含任何真实患者信息；姓名/电话为随机生成；
- 业务指标均为演示数据，不代表真实机构；
- 固定随机种子，输出可完全复现；
- schema 依据：`auraderm.canonical.model`（SCHEMA_VERSION=2.0.0）。
"""

from __future__ import annotations

import json
import random
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from auraderm.canonical.model import (
    APPOINTMENT_SOURCES,
    APPOINTMENT_STATUS,
    BODY_AREAS,
    CHANNELS,
    CLINICS,
    CONSENT_STATUS,
    CONSULT_RESULTS,
    CONSULT_TYPES,
    DEPARTMENTS,
    FOCUS_AREAS,
    FOLLOWUP_RESULTS,
    NEED_TAGS,
    RISK_FLAGS,
    TREATMENT_STATUS,
    TREATMENT_TYPES,
)
from auraderm.config import get_settings

SYNTHETIC_VERSION = "2.0.0"
SYNTHETIC_SCHEMA_VERSION = "2.0.0"

SURNAMES = ["王", "李", "张", "刘", "陈", "杨", "赵", "黄", "周", "吴", "徐", "孙", "马", "朱", "胡", "郭"]
GIVEN_M = ["伟", "强", "磊", "军", "洋", "勇", "杰", "涛", "明", "超", "斌", "宇"]
GIVEN_F = ["芳", "娜", "敏", "静", "丽", "婷", "燕", "玲", "欣", "洁", "颖", "雪"]
CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都", "南京", "武汉", "西安", "苏州"]
CONSULTANT_NAMES = ["小张", "小李", "小陈", "小王", "小刘", "小赵", "小黄", "小周"]
DOCTOR_NAMES = ["林医生", "陈医生", "刘医生", "赵医生", "黄医生", "周医生", "吴医生", "郑医生"]


class InjectionConfig:
    """数据质量问题注入配置（全部可控，默认演示档）。"""

    def __init__(self, **kw) -> None:  # noqa: ANN003
        self.missing_phone_rate = kw.get("missing_phone_rate", 0.04)
        self.missing_age_rate = kw.get("missing_age_rate", 0.06)
        self.dup_customer_n = kw.get("dup_customer_n", 5)
        self.pii_rate = kw.get("pii_rate", 0.05)
        self.outlier_satisfaction_n = kw.get("outlier_satisfaction_n", 3)
        self.date_mix_rate = kw.get("date_mix_rate", 0.15)
        self.enum_error_rate = kw.get("enum_error_rate", 0.03)
        self.fk_orphan_n = kw.get("fk_orphan_n", 4)
        self.time_logic_n = kw.get("time_logic_n", 3)
        self.dup_appointment_n = kw.get("dup_appointment_n", 3)
        self.bool_string_rate = kw.get("bool_string_rate", 0.05)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _fake_phone(rng: random.Random) -> str:
    return f"1{rng.choice('3456789')}{rng.randint(100000000, 999999999)}"


def _fake_name(rng: random.Random, gender: str) -> str:
    given = GIVEN_M if gender == "male" else GIVEN_F
    return rng.choice(SURNAMES) + rng.choice(given) + (rng.choice(given) if rng.random() < 0.3 else "")


def _dt(rng: random.Random, start: date, end: date) -> datetime:
    span = (end - start).days
    s = datetime(start.year, start.month, start.day)  # date+timedelta 会丢弃时分，需先转 datetime
    return s + timedelta(days=rng.randint(0, span), hours=rng.randint(9, 19),
                         minutes=rng.choice([0, 15, 30, 45]))


def _iso_dt(dt_: datetime) -> str:
    return dt_.strftime("%Y-%m-%d %H:%M")


def _mixed_dt(dt_: datetime) -> str:
    """随机输出一种不规范日期时间格式。"""
    style = random.Random(int(dt_.timestamp()) % 1000).randint(0, 2)
    if style == 0:
        return dt_.strftime("%Y/%m/%d %H:%M")
    if style == 1:
        return dt_.strftime("%Y年%m月%d日 %H:%M")
    return dt_.strftime("%Y-%m-%dT%H:%M")


def _mix_date(dt_: date) -> str:
    style = random.Random(int(dt_.toordinal()) % 1000).randint(0, 3)
    if style == 0:
        return dt_.strftime("%Y/%m/%d")
    if style == 1:
        return dt_.strftime("%Y%m%d")
    if style == 2:
        return f"{dt_.year}年{dt_.month}月{dt_.day}日"
    return dt_.isoformat()


def generate_clinic_dataset(seed: int = 42, n_customers: int = 800, n_treatments: int = 1800,
                            injection: InjectionConfig | None = None) -> dict[str, pl.DataFrame]:
    """生成整套 canonical 演示表（确定性）。返回 {table_name: DataFrame}。"""
    rng = random.Random(seed)
    inj = injection or InjectionConfig()
    t0, t1 = date(2023, 1, 1), date(2025, 6, 30)

    # ---- staff ----
    staff_rows = []
    for i, name in enumerate(CONSULTANT_NAMES + DOCTOR_NAMES, start=1):
        role = "consultant" if i <= len(CONSULTANT_NAMES) else "doctor"
        staff_rows.append({"staff_id": f"S{i:03d}", "staff_name": name, "role": role,
                           "department": rng.choice(DEPARTMENTS)})
    df_staff = pl.DataFrame(staff_rows)

    # ---- customers ----
    customers: list[dict] = []
    for i in range(1, n_customers + 1):
        gender = "female" if rng.random() < 0.78 else "male"
        age = rng.randint(18, 65)
        if rng.random() < inj.missing_age_rate:
            age = None
        elif rng.random() < 0.02:
            age = rng.choice([150, 7, 95])  # 异常年龄注入
        phone = _fake_phone(rng) if rng.random() >= inj.missing_phone_rate else None
        consent = rng.choice(CONSENT_STATUS)
        if rng.random() < inj.enum_error_rate:
            consent = "maybe"  # 枚举异常
        customers.append({
            "customer_id": f"C{i:05d}",
            "customer_name": _fake_name(rng, gender),  # PII（治理演示）
            "age": age,
            "gender": gender,
            "city": rng.choice(CITIES),
            "source_channel": rng.choice(CHANNELS),
            "first_consult_date": _mix_date(_dt(rng, t0, t1).date()),
            "consent_status": consent,
            "phone": phone,
        })
    # PII 注入
    for _ in range(int(n_customers * inj.pii_rate)):
        row = rng.choice(customers)
        row["phone"] = row["phone"] or _fake_phone(rng)
        row["customer_name"] = row["customer_name"] + "（备注：13900001111）"
    # 重复客户
    for _ in range(inj.dup_customer_n):
        src = rng.choice(customers)
        customers.append({**src, "customer_id": src["customer_id"],
                          "customer_name": src["customer_name"] + "（重复）"})
    df_customers = pl.DataFrame(customers)

    # ---- appointments ----
    appointments: list[dict] = []
    for i in range(1, n_customers * 3 + 1):
        cid = f"C{rng.randint(1, n_customers):05d}"
        sched = _dt(rng, t0, t1)
        status = rng.choices(APPOINTMENT_STATUS, weights=[0.45, 0.35, 0.12, 0.08])[0]
        if rng.random() < inj.enum_error_rate:
            status = "booked"  # 枚举异常
        arrival = None
        if status == "arrived":
            arrival = sched + timedelta(minutes=rng.randint(-30, 60))
            if rng.random() < inj.time_logic_n / (n_customers * 3):
                arrival = sched - timedelta(days=1)  # 时间逻辑错误：先到诊后预约
        elif status == "noshow" and rng.random() < 0.3:
            arrival = sched + timedelta(minutes=5)  # 逻辑错误：爽约却有到诊时间
        appointments.append({
            "appointment_id": f"A{i:06d}",
            "customer_id": cid,
            "scheduled_time": _mixed_dt(sched) if rng.random() < inj.date_mix_rate else _iso_dt(sched),
            "arrival_time": _iso_dt(arrival) if arrival else None,
            "status": status,
            "consultant_id": f"S{rng.randint(1, 8):03d}",
            "clinic": rng.choice(CLINICS),
            "department": rng.choice(DEPARTMENTS),
            "source": rng.choice(APPOINTMENT_SOURCES),
        })
    # 重复预约
    for _ in range(inj.dup_appointment_n):
        src = rng.choice(appointments)
        appointments.append({**src, "appointment_id": src["appointment_id"]})
    # 外键孤儿：consultant_id 指向不存在的 staff
    for j in range(inj.fk_orphan_n):
        appointments[rng.randint(0, len(appointments) - 1)]["consultant_id"] = f"S{j + 999:03d}"
    df_appointments = pl.DataFrame(appointments)

    # ---- consultations ----
    consults: list[dict] = []
    n_consults = n_customers * 2
    for i in range(1, n_consults + 1):
        converted = rng.random() < 0.42
        conv_val: object = converted
        if rng.random() < inj.bool_string_rate:
            conv_val = "是" if converted else "否"  # 类型错误注入
        result = rng.choice(CONSULT_RESULTS)
        if rng.random() < inj.enum_error_rate:
            result = "maybe"
        consults.append({
            "consultation_id": f"K{i:06d}",
            "customer_id": f"C{rng.randint(1, n_customers):05d}",
            "appointment_id": f"A{rng.randint(1, n_customers * 3):06d}",
            "consult_date": _mix_date(_dt(rng, t0, t1).date()),
            "consult_type": rng.choice(CONSULT_TYPES),
            "focus_area": rng.choice(FOCUS_AREAS),
            "need_tags": rng.choice(NEED_TAGS) + ("," + rng.choice(NEED_TAGS) if rng.random() < 0.4 else ""),
            "risk_flags": rng.choice(RISK_FLAGS) if rng.random() < 0.1 else None,
            "result": result,
            "converted": conv_val,
        })
    for j in range(inj.fk_orphan_n):
        consults[rng.randint(0, len(consults) - 1)]["customer_id"] = f"C{j + 90000:05d}"
    df_consults = pl.DataFrame(consults)

    # ---- treatments ----
    treats: list[dict] = []
    canonical_names = sorted(TREATMENT_TYPES)
    for i in range(1, n_treatments + 1):
        canonical = rng.choice(canonical_names)
        tdate = _dt(rng, t0, t1).date()
        price = rng.uniform(300, 30000)
        band = next((b for lo, hi, b in [(0, 1000, "<1k"), (1000, 5000, "1k-5k"), (5000, 15000, "5k-15k"),
                                         (15000, 1e9, "15k+")] if lo <= price < hi), "1k-5k")
        if rng.random() < inj.enum_error_rate:
            band = "超值套餐"
        treats.append({
            "treatment_id": f"T{i:06d}",
            "customer_id": f"C{rng.randint(1, n_customers):05d}",
            "consultation_id": f"K{rng.randint(1, n_consults):06d}",
            "treatment_type": canonical,
            "body_area": rng.choice(BODY_AREAS),
            "treatment_date": tdate.isoformat(),
            "practitioner_id": f"S{rng.randint(9, 16):03d}",
            "course_info": rng.choice([None, "单次", "3 次疗程第 1 次", "3 次疗程第 2 次", "5 次疗程"]),
            "price_band": band,
            "status": rng.choices(TREATMENT_STATUS, weights=[0.75, 0.1, 0.1, 0.05])[0],
        })
    for j in range(inj.fk_orphan_n):
        treats[rng.randint(0, len(treats) - 1)]["practitioner_id"] = f"S{j + 800:03d}"
    df_treats = pl.DataFrame(treats)

    # ---- follow_ups ----
    fus: list[dict] = []
    for i in range(1, n_treatments):
        if rng.random() < 0.45:
            continue
        tdate = _dt(rng, t0, t1).date()
        fdate = tdate + timedelta(days=rng.randint(1, 120))
        if rng.random() < inj.time_logic_n / n_treatments:
            fdate = tdate - timedelta(days=5)  # 时间逻辑错误：随访早于治疗
        satisfaction = rng.choices([5, 4, 3, 2, 1], weights=[0.45, 0.3, 0.15, 0.07, 0.03])[0]
        if rng.random() < inj.outlier_satisfaction_n / n_treatments:
            satisfaction = 9
        revisit = rng.random() < 0.28
        if rng.random() < inj.bool_string_rate:
            revisit = "y"
        fus.append({
            "followup_id": f"F{i:06d}",
            "customer_id": f"C{rng.randint(1, n_customers):05d}",
            "treatment_id": f"T{rng.randint(1, n_treatments):06d}",
            "followup_date": fdate.isoformat(),
            "revisit": revisit,
            "satisfaction": satisfaction,
            "adverse_flag": rng.random() < 0.05,
            "result_status": rng.choice(FOLLOWUP_RESULTS),
        })
    df_fu = pl.DataFrame(fus)

    # ---- daily_operations（经营流水，营收趋势用） ----
    daily: list[dict] = []
    for i in range(1, 300):
        d = _dt(rng, date(2024, 1, 1), date(2025, 6, 30)).date()
        daily.append({
            "record_id": i,
            "record_date": d.isoformat(),
            "amount": rng.randint(20, 120) * 1000,
            "department": rng.choice(DEPARTMENTS),
            "customer_id": f"C{rng.randint(1, n_customers):05d}",
        })
    df_daily = pl.DataFrame(daily)

    return {
        "customers": df_customers,
        "appointments": df_appointments,
        "consultations": df_consults,
        "treatments": df_treats,
        "follow_ups": df_fu,
        "daily_operations": df_daily,
        "staff": df_staff,
    }


def write_clinic_dataset(seed: int = 42, n_customers: int = 800, n_treatments: int = 1800,
                         injection: InjectionConfig | None = None) -> dict[str, Path]:
    """生成并落盘到 data/synthetic/raw/，写入 manifest（synthetic=true，含种子/注入配置/schema 版本）。"""
    s = get_settings()
    out_dir = s.synthetic_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    inj = injection or InjectionConfig()
    tables = generate_clinic_dataset(seed=seed, n_customers=n_customers,
                                     n_treatments=n_treatments, injection=inj)
    paths: dict[str, Path] = {}
    for name, df in tables.items():
        p = out_dir / f"{name}.csv"
        df.write_csv(p)
        paths[name] = p

    manifest = {
        "synthetic": True,
        "version": SYNTHETIC_VERSION,
        "schema_version": SYNTHETIC_SCHEMA_VERSION,
        "seed": seed,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tables": {k: {"rows": len(v), "path": str(p)} for k, v, p in
                   ((k, v, paths[k]) for k, v in tables.items())},
        "injection": inj.to_dict(),
        "disclaimer": "本数据为虚构演示数据，不包含任何真实患者信息；"
                      "业务指标不代表任何真实机构；禁止用于真实业务决策。",
    }
    mpath = s.synthetic_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths


def generate_synthetic_images(n: int = 64, size: int = 28, classes: int = 2, seed: int = 7
                              ) -> tuple[object, object]:
    """生成可学习的最小合成图像集（CI/smoke 用，不入库）。"""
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
