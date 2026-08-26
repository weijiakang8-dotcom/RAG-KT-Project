"""CLI 冒烟测试（无网络、无真实数据）。"""

from __future__ import annotations

from typer.testing import CliRunner

from auraderm.cli import app

runner = CliRunner()


def test_info():
    r = runner.invoke(app, ["info"])
    assert r.exit_code == 0
    assert "AuraDerm" in r.output


def test_synth_and_govern(tmp_settings):
    r = runner.invoke(app, ["synth", "--seed", "3", "--n-customers", "40", "--n-treatments", "80"])
    assert r.exit_code == 0, r.output
    r2 = runner.invoke(app, ["govern", "--rule-set", "clinic_canonical"])
    assert r2.exit_code == 0, r2.output
    assert "治理完成" in r2.output
    assert "[after" in r2.output  # 治理闭环 before→after 已执行


def test_quality_report(tmp_settings):
    runner.invoke(app, ["synth", "--seed", "4", "--n-customers", "40", "--n-treatments", "80"])
    r = runner.invoke(app, ["quality", "customers", "--rule-set", "clinic_canonical"])
    assert r.exit_code == 0, r.output
    assert "质量总分" in r.output


def test_report_command(tmp_settings):
    runner.invoke(app, ["synth", "--seed", "5", "--n-customers", "30", "--n-treatments", "60"])
    r = runner.invoke(app, ["report"])
    assert r.exit_code == 0, r.output


def test_train_conversion_and_predict(tmp_settings):
    """业务预测（合成演示）CLI 闭环。"""
    runner.invoke(app, ["synth", "--seed", "6", "--n-customers", "60", "--n-treatments", "120"])
    runner.invoke(app, ["govern", "--rule-set", "clinic_canonical"])
    r = runner.invoke(app, ["train-conversion", "--seed", "42"])
    assert r.exit_code == 0, r.output
    assert '"synthetic": true' in r.output or "synthetic" in r.output
    r2 = runner.invoke(app, ["predict-record"])
    assert r2.exit_code == 0, r2.output
    assert "probability" in r2.output
