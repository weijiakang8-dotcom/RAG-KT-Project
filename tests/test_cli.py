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
    r = runner.invoke(app, ["synth", "--seed", "3", "--n-patients", "40", "--n-procedures", "80"])
    assert r.exit_code == 0, r.output
    r2 = runner.invoke(app, ["govern", "--rule-set", "clinic_operations"])
    assert r2.exit_code == 0, r2.output
    assert "治理完成" in r2.output


def test_quality_report(tmp_settings):
    runner.invoke(app, ["synth", "--seed", "4", "--n-patients", "40", "--n-procedures", "80"])
    r = runner.invoke(app, ["quality", "clinic_operations"])
    assert r.exit_code == 0
    assert "质量总分" in r.output


def test_report_command(tmp_settings):
    runner.invoke(app, ["synth", "--seed", "5", "--n-patients", "30", "--n-procedures", "60"])
    r = runner.invoke(app, ["report"])
    assert r.exit_code == 0, r.output
