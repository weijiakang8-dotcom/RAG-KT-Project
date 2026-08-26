"""真实数据端到端压测（20 轮）。

每轮执行：
1. API 健康检查
2. 真实影像预测（Fitzpatrick17k 真实临床照片 × 8，走 InferenceModel 真实推理路径）
3. 批量预测（×3）
4. 指标确定性（同一端点连续两次结果必须一致——防止非确定性回归）
5. 治理闭环（quality run 断言 schema 完整）
6. 业务预测记录（synthetic 标记）
7. 数据集 schema 完整性

运行：AURADERM_ROOT_DIR=... PYTHONPATH=src python scripts/stress_test.py [--rounds 20]
退出码 0 = 全部通过；非 0 = 有失败（输出详情）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from auraderm.config import get_settings  # noqa: E402

ROUNDS = 20
REAL_IMAGES: list[Path] = []


def _collect_real_images() -> None:
    """收集真实数据图像（Fitzpatrick17k atlas 临床照片 + DermaMNIST-C 转 PNG）。"""
    global REAL_IMAGES
    s = get_settings()
    fp = s.raw_dir / "fitzpatrick17k_atlas" / "images"
    if fp.exists():
        REAL_IMAGES = sorted(fp.glob("*.jpg"))[:12]
    if len(REAL_IMAGES) < 8:
        import numpy as np  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        npz = s.raw_dir / "dermamnist_c" / "dermamnist_corrected_28.npz"
        if npz.exists():
            data = np.load(npz)
            for i in range(min(12, len(REAL_IMAGES) * -1 + 12)):
                if len(REAL_IMAGES) >= 8:
                    break
                img = data["images"][i * 7]
                p = s.uploads_dir / ".stress" / f"dmn_{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(p)
                REAL_IMAGES.append(p)
    if len(REAL_IMAGES) < 8:
        raise RuntimeError("真实图像不足（需要 Fitzpatrick images/ 或 DermaMNIST npz）")


def _round(round_no: int, errors: list[str]) -> bool:
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from auraderm.api.app import create_app, clear_metric_cache  # noqa: PLC0415

    client = TestClient(create_app())
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        if not cond:
            ok = False
            errors.append(f"  第{round_no}轮 [{name}] 失败: {detail}")

    # 1) 健康
    h = client.get("/health")
    check("health", h.status_code == 200 and h.json().get("status") == "ok", str(h.text[:120]))

    # 2) 真实影像预测 ×8（真实模型真实图像）
    from auraderm.api.app import _get_model  # noqa: PLC0415

    try:
        model = _get_model()
        for i, img_path in enumerate(REAL_IMAGES[:8]):
            r = model.predict_one(Path(img_path))
            check(f"image_predict[{i}]", 0.0 <= r["probability"] <= 1.0 and r["risk_level"] in ("high", "medium", "low"),
                  str(r)[:120])
    except Exception as e:  # noqa: BLE001
        check("image_predict", False, str(e)[:200])

    # 3) 批量预测（API multipart ×3）
    try:
        files = [("files", (p.name, p.read_bytes(), "image/jpeg")) for p in REAL_IMAGES[:3]]
        r = client.post("/api/predict/batch", files=files)
        check("batch_predict", r.status_code == 200 and len(r.json()) == 3, str(r.text[:150]))
    except Exception as e:  # noqa: BLE001
        check("batch_predict", False, str(e)[:200])

    # 4) 指标确定性（缓存清空后连续两次一致）
    clear_metric_cache()
    a1 = client.get("/api/analytics/overview").json()
    a2 = client.get("/api/analytics/overview").json()
    check("metrics_deterministic", a1 == a2, "两次 overview 结果不一致")
    check("metrics_schema", "total_records" in a1 and "key_metrics" in a1, str(a1.keys()))

    # 5) 治理闭环
    r = client.post("/api/quality/run", json={"entity": "consultations",
                                              "rule_set": "clinic_canonical", "phase": "before"})
    check("quality_run", r.status_code == 200 and 0 <= r.json().get("score", -1) <= 100
          and r.json().get("status") in ("passed", "warning", "failed"), str(r.text[:150]))

    # 6) 业务预测记录（synthetic 标记）
    r = client.post("/api/predict/record", json={"record": {
        "age_group": "26-35", "gender": "female", "source_channel": "微信",
        "consent_status": "granted", "consult_type": "初诊", "focus_area": "面部",
        "n_appointments": 2, "n_arrived": 2, "n_noshow": 0, "n_treatments": 1,
        "risk_flags": None, "need_tags": "祛斑"}})
    check("predict_record", r.status_code == 200 and r.json().get("synthetic") is True
          and "disclaimer" in r.json(), str(r.text[:150]))

    # 7) 数据集 schema 完整性
    r = client.get("/api/datasets/customers/schema")
    check("dataset_schema", r.status_code == 200 and r.json().get("schema_version") == "2.0.0",
          str(r.text[:150]))

    # 8) 模型列表
    r = client.get("/api/models")
    check("models_list", r.status_code == 200, str(r.text[:150]))

    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    args = parser.parse_args()

    _collect_real_images()
    print(f"真实图像源: {len(REAL_IMAGES)} 张（{REAL_IMAGES[0].parent.name}）")
    errors: list[str] = []
    passed = 0
    for r in range(1, args.rounds + 1):
        round_ok = _round(r, errors)
        if round_ok:
            passed += 1
            print(f"第 {r:>2} 轮 PASS（{len(REAL_IMAGES[:8])} 张真实图像预测 + 7 项检查）")
        else:
            print(f"第 {r:>2} 轮 FAIL")
    print(f"\n结果: {passed}/{args.rounds} 轮通过")
    if errors:
        print("失败明细：")
        for e in errors[:30]:
            print(e)
        # 清理压测产物
        _cleanup()
        return 1
    _cleanup()
    print("全部通过 ✔")
    return 0


def _cleanup() -> None:
    """清理压测产物（预测记录/图像副本/临时文件），保持工作台面干净。"""
    s = get_settings()
    for p in [s.uploads_dir / ".stress", s.uploads_dir / "predictions"]:
        import shutil  # noqa: PLC0415

        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
    pred = s.governed_dir / "predictions.jsonl"
    if pred.exists():
        pred.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
