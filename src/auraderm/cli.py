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
    typer.echo(f"  LLM: {'启用' if (S.llm_enabled and S.llm_api_key) else '关闭（模板降级）'}")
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
def synth(seed: int = 42, n_patients: int = 800, n_procedures: int = 2000) -> None:
    """生成合成医美机构演示数据（synthetic=true）。"""
    from auraderm.synthetic.generator import write_clinic_dataset

    paths = write_clinic_dataset(seed=seed, n_patients=n_patients, n_procedures=n_procedures)
    for k, p in paths.items():
        typer.echo(f"✓ {k}: {p}（{p.stat().st_size/1e3:.0f} KB）")
    typer.echo("注意：合成数据仅用于演示/测试，禁止用于模型训练与评估。")


@app.command()
def govern(rule_set: str = typer.Option("clinic_operations", help="规则集（clinic_operations/dermamnist_metadata/fitzpatrick_metadata/generic）")) -> None:
    """治理：真实数据预处理 + 合成表质量检查 + 标准化修复。"""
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
    # 2) 合成表修复
    from auraderm.governance.fixes import run_standardization

    fixed = run_standardization()
    typer.echo(f"✓ 合成表标准化: {list(fixed.keys())}")
    # 3) 质量评分
    from auraderm.governance.engine import QualityEngine

    engine = QualityEngine(rule_set=rule_set)
    if rule_set == "clinic_operations" and (S.synthetic_dir / "governed" / "patients.parquet").exists():
        import polars as pl

        df = pl.read_parquet(S.synthetic_dir / "governed" / "patients.parquet")
        report = engine.run(df, "clinic_operations(修复后)")
        typer.echo(f"✓ 修复后质量分: {report.score}/100（维度: {report.dimensions}）")
    typer.echo("治理完成。")


@app.command()
def quality(dataset: str = typer.Argument("clinic_operations"),
            rule_set: str = typer.Option("clinic_operations")) -> None:
    """对指定数据集运行质量检查并输出报告。"""
    import polars as pl

    from auraderm.governance.engine import QualityEngine

    if dataset == "clinic_operations":
        p = S.synthetic_dir / "raw" / "patients.csv"
        if not p.exists():
            typer.secho("合成数据不存在，请先 auraderm synth", fg=typer.colors.RED)
            raise typer.Exit(1)
        df = pl.read_csv(p)
    elif dataset == "dermamnist_metadata":
        df = pl.from_pandas(__import__("pandas").read_parquet(S.governed_dir / "dermamnist_c" / "metadata.parquet"))
    elif dataset == "fitzpatrick_metadata":
        df = pl.from_pandas(__import__("pandas").read_parquet(S.governed_dir / "fitzpatrick17k" / "metadata.parquet"))
        if "url_domain" not in df.columns:
            df = df.with_columns(pl.col("url").str.split("/").list.get(2).alias("url_domain"))
    else:
        typer.secho(f"未知数据集: {dataset}", fg=typer.colors.RED)
        raise typer.Exit(1)
    report = QualityEngine(rule_set=rule_set).run(df, dataset)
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
