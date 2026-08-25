"""实验登记器不可变性与审计测试。"""

from __future__ import annotations

import pytest

from auraderm.experiment.registry import RunRegistry


def test_registry_lifecycle(tmp_settings):
    reg = RunRegistry()
    run_id = reg.start("test_task", {"a": 1}, data_versions={"ds": "v1"})
    reg.metric("test_task", run_id, "auc", 0.9, step=3)
    reg.metric("test_task", run_id, "auc", 0.95, step=5)
    run_dir = reg.run_dir("test_task", run_id)
    p = run_dir / "tmp_artifact.txt"
    p.write_text("data")
    reg.artifact("test_task", run_id, p)
    reg.finalize("test_task", run_id, {"auc": 0.95})

    # 防覆盖：同一 run 不能再 finalize
    with pytest.raises(RuntimeError):
        reg.finalize("test_task", run_id, {"auc": 0.99})
    # 防覆盖：同一产物不能重复登记
    with pytest.raises(RuntimeError):
        reg.artifact("test_task", run_id, p)

    show = reg.show("test_task", run_id)
    assert show["summary"]["auc"] == 0.95
    assert len(show["metrics"]) == 2
    assert show["run"]["data_versions"] == {"ds": "v1"}
    # 汇总 CSV 已写入且唯一
    agg = tmp_settings.experiments_dir / "results_summary.csv"
    lines = agg.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2  # header + 1 run


def test_registry_git_sha():
    assert RunRegistry().base.exists()
    from auraderm.experiment.registry import git_sha

    assert isinstance(git_sha(), str)
