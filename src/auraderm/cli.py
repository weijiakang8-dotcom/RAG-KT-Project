"""AuraDerm CLI：下载/校验/治理/合成/训练/评估/推理/服务。"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import typer

from auraderm import __version__
from auraderm.config import get_settings, setup_logging

app = typer.Typer(help="AuraDerm 医美数据治理与分析平台 CLI", no_args_is_help=True)
setup_logging()
logger = logging.getLogger(__name__)
S = get_settings()


@app.command()
def info() -> None:
    """环境、数据集与模型状态。"""
    from auraderm.data.versioning import load_versions

    typer.echo(f"AuraDerm v{__version__}")
    typer.echo(f"  设备: {S.resolved_device}")
    llm_ok = bool(S.llm_enabled and S.llm_api_key and S.llm_base_url)
    typer.echo(f"  LLM: {'已配置（' + S.llm_model + '）' if llm_ok else '未配置（模板降级，可运行 auraderm llm-check 查看配置方式）'}")
    versions = load_versions()
    if versions:
        typer.echo("  已登记数据集:")
        for ds, vmap in versions.items():
            for ver, raw in vmap.items():
                typer.echo(f"    - {ds}@{ver}（{len(raw['files'])} 文件）")
    else:
        typer.echo("  数据集: 未登记（auraderm download）")
    from auraderm.experiment.registry import RunRegistry

    runs = RunRegistry().list_runs()
    typer.echo(f"  实验: {len(runs)} 个 run（registry）")


@app.command()
def ingest(path: Path = typer.Argument(..., exists=True, help="数据文件（csv/xlsx/json/parquet）"),
           entity: str = typer.Option("customers", help="业务类型：customers/appointments/consultations/treatments/follow_ups"),
           name: str = typer.Option("", help="数据集名称（默认自动生成）"),
           mapping: str = typer.Option("", help="手动映射：上传列=字段,列2=字段2（默认自动推断）")) -> None:
    """接入真实业务数据（用户上传，source=user.uploaded，本地保存）。"""
    from auraderm.ingest.service import ENTITY_CN, ingest_file, suggest_mapping

    if entity not in ENTITY_CN:
        typer.secho(f"未知业务类型: {entity}（可选 {list(ENTITY_CN)}）", fg=typer.colors.RED)
        raise typer.Exit(1)

    from auraderm.ingest.service import parse_upload

    df = parse_upload(path)
    auto, unmapped = suggest_mapping(df, entity)
    typer.echo(f"文件: {path.name}｜行数: {len(df)}｜列: {list(df.columns)}")
    if mapping:
        mp = dict(item.split("=") for item in mapping.split(",") if "=" in item)
    else:
        mp = auto
        if mp:
            typer.echo("自动推断的字段映射：")
            for src, dst in mp.items():
                typer.echo(f"  {src} -> {dst}")
        else:
            typer.secho("无法推断映射，请用 --mapping '列=字段' 手动指定", fg=typer.colors.RED)
            raise typer.Exit(1)
    if unmapped:
        typer.echo(f"未映射列（保留原名）: {unmapped}")
    r = ingest_file(path, entity, mapping=mp, dataset_name=name or None)
    typer.echo(f"✓ 接入完成: {r.dataset_id}（{r.rows} 行，sha256={r.sha256[:12]}）")
    typer.echo("  数据来源标记: source=user.uploaded, synthetic=false（本地保存，不进 git）")


@app.command()
def uploads() -> None:
    """列出用户上传的真实数据。"""
    from auraderm.ingest.service import list_uploads

    ups = list_uploads()
    if not ups:
        typer.echo("暂无用户上传数据（auraderm ingest <file>）")
        return
    for u in ups:
        typer.echo(f"  {u['dataset_id']}｜{u['entity_cn']}｜{u['rows']} 行｜映射 {len(u['mapping'])} 字段｜{u['uploaded_at']}")


@app.command()
def llm_check() -> None:
    """检查 LLM 配置并尝试真实调用（未配置时给出配置方式）。"""
    from auraderm.llm.providers import OpenAICompatibleProvider

    base, key, model = S.llm_base_url, S.llm_api_key, S.llm_model
    if not (S.llm_enabled and base and key and model):
        typer.secho("LLM 未配置。配置方式（三选一）：", fg=typer.colors.YELLOW)
        typer.echo("  1) 环境变量：")
        typer.echo("     export AURADERM_LLM_ENABLED=true")
        typer.echo("     export AURADERM_LLM_BASE_URL=https://api.deepseek.com/v1")
        typer.echo("     export AURADERM_LLM_API_KEY=sk-xxxx")
        typer.echo("     export AURADERM_LLM_MODEL=deepseek-chat")
        typer.echo("  2) 复制 .env.example 为 .env 并填写（.env 已被 gitignore，不会提交）")
        typer.echo("  3) 任意 OpenAI-compatible 端点均可（OpenAI/DeepSeek/通义/本地 vLLM 等）")
        raise typer.Exit(1)
    provider = OpenAICompatibleProvider(base_url=base, api_key=key, model=model)
    typer.echo(f"尝试调用 {model} @ {base} ...")
    try:
        reply = provider.chat([{"role": "user", "content": "请只回复：OK"}], temperature=0)
        typer.echo(f"✓ LLM 调用成功（{len(reply)} 字符）：{reply[:40]}")
    except Exception as e:  # noqa: BLE001
        typer.secho(f"✘ LLM 调用失败: {e}", fg=typer.colors.RED)
        raise typer.Exit(1) from e


@app.command()
def download(skip_images: bool = typer.Option(False, help="跳过图像下载（仅元数据/档案）"),
             force: bool = typer.Option(False, help="允许覆盖版本登记（留审计）")) -> None:
    """下载真实公开数据集并登记版本（幂等、校验）。"""
    from auraderm.data.download import download_all

    t0 = time.time()
    manifests = download_all(force=force, skip_images=skip_images)
    for m in manifests:
        typer.echo(f"✓ {m.dataset}@{m.version}（{len(m.files)} 文件, {m.total_size()/1e6:.1f} MB）")
    typer.echo(f"完成，耗时 {time.time()-t0:.0f}s")


@app.command()
def verify() -> None:
    """校验所有已登记数据集完整性。"""
    from auraderm.data.download import verify_all

    result = verify_all()
    ok = True
    for ds, files in result.items():
        for name, status in files.items():
            if status != "ok":
                ok = False
            typer.echo(f"{ds} / {name}: {status}")
    typer.echo("全部通过 ✔" if ok else "存在缺失或校验失败 ✘")


@app.command()
def synth(seed: int = 42, n_customers: int = 800, n_treatments: int = 1800) -> None:
    """生成合成医美机构演示数据（synthetic=true，canonical schema v2）。"""
    from auraderm.synthetic.generator import write_clinic_dataset

    paths = write_clinic_dataset(seed=seed, n_customers=n_customers, n_treatments=n_treatments)
    for k, p in paths.items():
        typer.echo(f"✓ {k}: {p}（{p.stat().st_size/1e3:.0f} KB）")
    typer.echo("注意：合成数据仅用于演示/测试，禁止用于模型训练与评估（业务预测除外，见 train-conversion）。")


@app.command()
def govern(rule_set: str = typer.Option("clinic_canonical",
                                        help="规则集（clinic_canonical/dermamnist_metadata/fitzpatrick_metadata/generic）")) -> None:
    """治理：真实数据预处理 + 合成表治理闭环（before→修复→after→对比）。"""
    # 1) 真实数据治理层
    from auraderm.data.preprocessing import govern_dermamnist, govern_fitzpatrick, govern_ham10000

    if (S.raw_dir / "dermamnist_c" / "dermamnist_corrected_28.npz").exists():
        r1 = govern_dermamnist()
        typer.echo(f"✓ DermaMNIST 治理: {r1['metadata_rows']} 行元数据")
    if (S.raw_dir / "fitzpatrick17k_atlas" / "metadata.parquet").exists():
        r2 = govern_fitzpatrick()
        typer.echo(f"✓ Fitzpatrick 治理: {r2['rows']} 行, 图像可用 {r2['images_available']}")
    if (S.raw_dir / "ham10000" / "ham10000.parquet").exists():
        r3 = govern_ham10000()
        typer.echo(f"✓ HAM10000 索引: {r3['rows']} 行, 关联修正标签 {r3['joined_with_corrected_labels']}")

    # 2) 合成表治理闭环：before → 修复 → after → 对比
    import polars as pl

    from auraderm.governance.engine import QualityEngine, compare_runs
    from auraderm.governance.fixes import run_standardization

    raw_dir = S.synthetic_dir / "raw"
    if not (raw_dir / "customers.csv").exists():
        typer.secho("合成数据不存在，请先 auraderm synth", fg=typer.colors.RED)
        raise typer.Exit(1)
    tables = {name: pl.read_csv(raw_dir / f"{name}.csv") for name in
              ["customers", "appointments", "consultations", "treatments", "follow_ups", "staff"]}
    engine = QualityEngine(rule_set=rule_set)
    before = {}
    for name in ["customers", "appointments", "consultations", "treatments", "follow_ups"]:
        r = engine.run(tables[name], name, tables=tables, phase="before", entity=name)
        before[name] = r
        typer.echo(f"  [before {name}] score={r.score} status={r.status} "
                   f"failed={r.summary['failed']} warning={r.summary['warning']}")

    fixed = run_standardization()
    typer.echo(f"✓ 合成表标准化: {list(fixed.keys())}")

    fixed_tables = {name: pl.read_parquet(p) for name, p in fixed.items()}
    for name in ["customers", "appointments", "consultations", "treatments", "follow_ups"]:
        r = engine.run(fixed_tables[name], f"{name}(修复后)", tables=fixed_tables,
                       phase="after", entity=name)
        c = compare_runs(before[name], r)
        typer.echo(f"  [after  {name}] score={r.score} status={r.status} "
                   f"delta={c['score_delta']:+.2f} fixed_rules={len(c['fixed_rules'])}")
    typer.echo("治理完成（真实数据只读预处理；合成数据发现→修复→再评分闭环）。")


@app.command()
def quality(entity: str = typer.Argument("customers", help="实体：customers/appointments/consultations/treatments/follow_ups 或 dermamnist_metadata/fitzpatrick_metadata"),
            rule_set: str = typer.Option("clinic_canonical"),
            phase: str = typer.Option("before", help="before=原始表 / after=治理后事实层")) -> None:
    """对指定实体运行质量检查并输出报告（canonical 规则按实体路由）。"""
    import polars as pl

    from auraderm.governance.engine import QualityEngine

    canonical_entities = ["customers", "appointments", "consultations", "treatments", "follow_ups"]
    if entity in canonical_entities:
        if phase == "after":
            p = S.synthetic_dir / "governed" / f"{entity}.parquet"
        else:
            p = S.synthetic_dir / "raw" / f"{entity}.csv"
        if not p.exists():
            typer.secho(f"数据不存在: {p}（请先 auraderm synth/govern）", fg=typer.colors.RED)
            raise typer.Exit(1)
        df = pl.read_parquet(p) if phase == "after" else pl.read_csv(p)
        tables = {}
        for name in canonical_entities:
            tp = S.synthetic_dir / ("governed" if phase == "after" else "raw") / f"{name}.csv"
            tp2 = S.synthetic_dir / ("governed" if phase == "after" else "raw") / f"{name}.parquet"
            if tp.exists():
                tables[name] = pl.read_csv(tp)
            elif tp2.exists():
                tables[name] = pl.read_parquet(tp2)
        if (S.synthetic_dir / "raw" / "staff.csv").exists():
            tables["staff"] = pl.read_csv(S.synthetic_dir / "raw" / "staff.csv")
        report = QualityEngine(rule_set=rule_set).run(df, f"{entity}({phase})", tables=tables,
                                                      entity=entity, phase=phase)
    elif entity == "dermamnist_metadata":
        df = pl.from_pandas(__import__("pandas").read_parquet(S.governed_dir / "dermamnist_c" / "metadata.parquet"))
        report = QualityEngine(rule_set="dermamnist_metadata").run(df, entity, entity="dermamnist")
    elif entity == "fitzpatrick_metadata":
        df = pl.from_pandas(__import__("pandas").read_parquet(S.governed_dir / "fitzpatrick17k" / "metadata.parquet"))
        if "url_domain" not in df.columns:
            df = df.with_columns(pl.col("url").str.split("/").list.get(2).alias("url_domain"))
        report = QualityEngine(rule_set="fitzpatrick_metadata").run(df, entity, entity="fitzpatrick")
    else:
        typer.secho(f"未知实体: {entity}", fg=typer.colors.RED)
        raise typer.Exit(1)
    typer.echo(report.to_markdown())


@app.command()
def dict_all() -> None:
    """为治理后数据集生成数据字典。"""
    import pandas as pd

    from auraderm.data.dictionary import build_data_dictionary

    for name in ["dermamnist_c", "fitzpatrick17k"]:
        p = S.governed_dir / name / "metadata.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            build_data_dictionary(df, name, out_dir=S.dictionary_dir)
            typer.echo(f"✓ 字典: {name}（{len(df)} 行）")


@app.command()
def train(model_name: str = typer.Option("efficientnet_b0", help="efficientnet_b0/resnet18/small_cnn"),
          data_version: str = typer.Option("corrected", help="corrected/original/extended"),
          epochs: int = typer.Option(12), batch_size: int = typer.Option(64),
          lr: float = typer.Option(1e-3), seeds: str = typer.Option("42", help="逗号分隔"),
          quick: bool = typer.Option(False, help="冒烟模式（2 epochs + 子集）"),
          pos_weight: float | None = typer.Option(None)) -> None:
    """训练恶性风险分层模型并登记实验（真实数据）。"""
    from auraderm.experiment.registry import RunRegistry
    from auraderm.ml.dataset import DATA_VERSIONS, load_dermamnist
    from auraderm.ml.evaluate import full_evaluation
    from auraderm.ml.train import TrainConfig, train_classifier

    load_dermamnist(data_version)  # 提前报错
    reg = RunRegistry()
    summaries = []
    for seed_s in [s.strip() for s in seeds.split(",")]:
        seed = int(seed_s)
        cfg = TrainConfig(model_name=model_name, data_version=data_version, binary=True,
                          epochs=2 if quick else epochs, batch_size=batch_size, lr=lr,
                          seed=seed, quick=quick, quick_subset=2000 if quick else 800,
                          pos_weight=pos_weight)
        run_id = reg.start("malignancy", cfg.to_dict(),
                           data_versions={"dermamnist_c": DATA_VERSIONS["dermamnist_c"]})
        run_dir = reg.run_dir("malignancy", run_id)
        metrics = train_classifier(cfg, registry=reg, run_id=run_id, out_dir=run_dir)
        # 完整评估（test，含 CI 与图表）
        import numpy as np  # noqa: PLC0415

        probs = np.load(run_dir / "test_probs.npy")
        labels = np.load(run_dir / "test_labels.npy")
        full = full_evaluation(probs, labels, out_dir=run_dir, seed=seed,
                               label_names=("良性", "恶性"))
        metrics["test"] = full
        # 产物入 run
        for f in ["best.pt", "config.json", "train_history.csv", "test_probs.npy", "test_labels.npy"]:
            reg.artifact("malignancy", run_id, run_dir / f)
        for p in sorted(run_dir.glob("*.png")):
            reg.artifact("malignancy", run_id, p)
        summary = {"model_name": model_name, "data_version": data_version, "seed": seed,
                   "val_auc": metrics["val_auc_best"], "test": full,
                   "train_seconds": metrics["train_seconds"], "run_id": run_id}
        reg.finalize("malignancy", run_id, summary)
        summaries.append(summary)
        typer.echo(f"✓ seed={seed} run={run_id} val_auc={metrics['val_auc_best']} "
                   f"test_auc={full.get('auc')} ci=[{full.get('auc_ci', {}).get('ci_low')},{full.get('auc_ci', {}).get('ci_high')}]")
    if len(summaries) > 1:
        import statistics  # noqa: PLC0415

        aucs = [s["test"]["auc"] for s in summaries]
        typer.echo(f"多 seed 汇总: test AUC {statistics.mean(aucs):.4f} ± {statistics.stdev(aucs):.4f} (n={len(aucs)})")


@app.command()
def external_eval(run_id: str = typer.Argument(..., help="malignancy run id"),
                  max_images: int = typer.Option(0, help="限制样本数（0=全部）")) -> None:
    """在 Fitzpatrick17k atlas 上做跨域外部验证（含肤色分层）。"""
    from auraderm.experiment.registry import RunRegistry
    from auraderm.ml.dataset import load_fitzpatrick_atlas
    from auraderm.ml.evaluate import external_evaluation
    from auraderm.ml.predict import InferenceModel

    reg = RunRegistry()
    run_dir = reg.run_dir("malignancy", run_id)
    model = InferenceModel(run_dir)
    atlas = load_fitzpatrick_atlas()
    out_dir = run_dir / "external"
    result = external_evaluation(
        model.model,
        lambda img: model._tensor(img),
        atlas.metadata[atlas.metadata["image_available"]].reset_index(drop=True),
        atlas.images_dir, out_dir, seed=42,
        max_images=max_images or None)
    (out_dir / "external_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    reg.artifact("malignancy", run_id, out_dir / "external_metrics.json")
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def baseline_metadata(seed: int = 42,
                      variant: str = typer.Option("clean", help="clean（无 dx_type，无泄漏）/ full（含 dx_type，有泄漏风险）")) -> None:
    """元数据基线（真实数据，证明影像信息不可替代；clean 为无泄漏对照）。"""
    from auraderm.experiment.registry import RunRegistry
    from auraderm.ml.tabular import run_metadata_baseline

    task = f"metadata_baseline_{variant}"
    reg = RunRegistry()
    run_id = reg.start(task, {"seed": seed, "model": "xgboost", "variant": variant},
                       data_versions={"dermamnist_c": "2024-06-11"})
    run_dir = reg.run_dir(task, run_id)
    m = run_metadata_baseline(out_dir=run_dir, seed=seed, variant=variant)
    reg.finalize(task, run_id, m)
    typer.echo(json.dumps(m, ensure_ascii=False, indent=2))


@app.command()
def train_conversion(seed: int = 42) -> None:
    """训练业务预测模型（咨询转化预测）——合成数据演示，synthetic=true。

    注意：本模型验证平台的端到端预测流程，不代表真实机构转化效果；
    合成数据目标为随机注入，模型性能接近随机是预期结果（诚实标注）。
    """
    from auraderm.ml.business import train_and_register

    m = train_and_register(seed=seed)
    typer.echo(json.dumps({k: v for k, v in m.items()
                           if k not in ("confusion_matrix", "feature_importance")},
                          ensure_ascii=False, indent=2))


@app.command()
def predict_record(model_dir: Path = typer.Option(None, help="转换模型目录（默认最新 run）"),
                   seed: int = typer.Option(42)) -> None:
    """业务预测单条推理演示（合成数据模型）。"""
    from auraderm.experiment.registry import RunRegistry
    from auraderm.ml.business import ConversionPredictor

    if model_dir is None:
        runs = RunRegistry().list_runs("xgb_conversion_demo")
        if not runs:
            typer.secho("无转换模型（先 auraderm train-conversion）", fg=typer.colors.RED)
            raise typer.Exit(1)
        model_dir = S.experiments_dir / "runs" / "xgb_conversion_demo" / runs[-1]["run_id"]
    predictor = ConversionPredictor(model_dir)
    record = {
        "age_group": "26-35", "gender": "female", "source_channel": "微信",
        "consent_status": "granted", "consult_type": "初诊", "focus_area": "面部",
        "n_appointments": 2, "n_arrived": 2, "n_noshow": 0, "n_treatments": 1,
        "risk_flags": None, "need_tags": "祛斑,抗衰",
    }
    typer.echo(json.dumps(predictor.predict_record(record), ensure_ascii=False, indent=2))


@app.command()
def ablation_labels(epochs: int = 12, seeds: str = "42") -> None:
    """标签质量消融：同一配置下用"原始标签"训练并对比。"""
    import statistics  # noqa: PLC0415

    from auraderm.experiment.registry import RunRegistry
    from auraderm.ml.evaluate import full_evaluation
    from auraderm.ml.train import TrainConfig, train_classifier

    reg = RunRegistry()
    aucs = []
    for seed_s in [s.strip() for s in seeds.split(",")]:
        seed = int(seed_s)
        cfg = TrainConfig(model_name="efficientnet_b0", data_version="original", binary=True,
                          epochs=epochs, seed=seed)
        run_id = reg.start("ablation_original_labels", cfg.to_dict())
        run_dir = reg.run_dir("ablation_original_labels", run_id)
        metrics = train_classifier(cfg, out_dir=run_dir)
        import numpy as np  # noqa: PLC0415

        probs = np.load(run_dir / "test_probs.npy")
        labels = np.load(run_dir / "test_labels.npy")
        full = full_evaluation(probs, labels, out_dir=run_dir, seed=seed)
        metrics["test"] = full
        reg.finalize("ablation_original_labels", run_id,
                     {"data_version": "original", "seed": seed, "test": full})
        aucs.append(full["auc"])
        typer.echo(f"✓ seed={seed} test_auc={full['auc']} (原始标签)")
    if len(aucs) > 1:
        typer.echo(f"原始标签汇总: {statistics.mean(aucs):.4f} ± {statistics.stdev(aucs):.4f}")


@app.command()
def explain(run_id: str = typer.Argument(...), n: int = 8) -> None:
    """对测试集样本生成 Grad-CAM 热力图。"""
    import torch  # noqa: PLC0415

    from auraderm.experiment.registry import RunRegistry
    from auraderm.ml.explain import explain_images
    from auraderm.ml.predict import InferenceModel
    from auraderm.ml.train import TrainConfig, _make_test_loader

    reg = RunRegistry()
    run_dir = reg.run_dir("malignancy", run_id)
    model = InferenceModel(run_dir)
    cfg = TrainConfig.from_dict(model.config)
    from auraderm.ml.dataset import load_dermamnist  # noqa: PLC0415

    data = load_dermamnist(cfg.data_version)
    loader = _make_test_loader(cfg, data, cfg.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    paths = explain_images(model.model, loader, device, run_dir / "explain", n_examples=n)
    for p in paths:
        reg.artifact("malignancy", run_id, p)
    typer.echo(f"生成 {len(paths)} 张热力图: {run_dir / 'explain'}")


@app.command()
def predict(image: Path = typer.Argument(..., exists=True),
            model_dir: Path | None = typer.Option(None, help="模型 run 目录（默认取最新）")) -> None:
    """单条推理。"""
    from auraderm.ml.predict import InferenceModel

    d = model_dir or _latest_run_dir()
    model = InferenceModel(d)
    typer.echo(json.dumps(model.predict_one(image), ensure_ascii=False, indent=2))


def _latest_run_dir() -> Path:
    from auraderm.api.app import _latest_model_dir

    d = _latest_model_dir()
    if d is None:
        typer.secho("无已训练模型（auraderm train）", fg=typer.colors.RED)
        raise typer.Exit(1)
    return d


@app.command()
def registry(action: str = typer.Argument("list", help="list/show"), run_id: str = typer.Option("")) -> None:
    """实验登记查看。"""
    from auraderm.experiment.registry import RunRegistry

    reg = RunRegistry()
    if action == "list":
        for r in reg.list_runs():
            typer.echo(f"{r['task']}/{r['run_id']} {r['config'].get('model_name','')} "
                       f"summary={json.dumps(r['summary'].get('test', {}).get('auc')) if r['summary'] else '-'}")
    elif action == "show" and run_id:
        typer.echo(json.dumps(reg.show(_task_of(run_id), run_id), ensure_ascii=False, indent=2))
    else:
        typer.secho("用法: registry list | registry show --run-id <id>", fg=typer.colors.RED)


def _task_of(run_id: str) -> str:
    from auraderm.experiment.registry import RunRegistry

    for r in RunRegistry().list_runs():
        if r["run_id"] == run_id:
            return r["task"]
    raise typer.BadParameter(f"run 不存在: {run_id}")


@app.command()
def report() -> None:
    """生成经营分析报告（确定性模板，可离线）。"""
    from auraderm.analytics.reports import generate_markdown_report, save_report

    md = generate_markdown_report()
    p = save_report(md)
    typer.echo(f"报告已保存: {p}")


@app.command()
def serve(port: int = typer.Option(S.api_port), host: str = typer.Option(S.api_host)) -> None:
    """启动 FastAPI 服务。"""
    import uvicorn

    typer.echo(f"AuraDerm API: http://{host}:{port}/docs")
    uvicorn.run("auraderm.api.app:app", host=host, port=port, reload=False)


@app.command()
def dashboard() -> None:
    """启动 Streamlit 角色化工作台。"""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    ui = Path(__file__).resolve().parent / "ui" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ui)], check=False)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
