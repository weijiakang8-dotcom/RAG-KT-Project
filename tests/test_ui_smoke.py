"""UI 冒烟测试：登录门禁 + 各角色页面无头渲染（Streamlit AppTest）。

覆盖：未登录显示登录表单；6 个角色账号登录后各自页面无异常。
需要合成数据与转换模型就绪（autouse fixture 保证）。
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.smoke

ACCOUNT_BY_ROLE = {
    "🏠 总览（管理者/全员）": "admin",
    "📋 运营/数据人员": "ops",
    "💼 管理者": "manager",
    "💬 咨询师/客服": "consultant",
    "🔬 医生/专业人员": "doctor",
    "🛠️ 技术/IT": "tech",
}


@pytest.fixture(autouse=True)
def _env_ready(tmp_settings):
    """确保合成数据/治理事实层/转换模型就绪。"""
    from auraderm.governance.fixes import run_standardization
    from auraderm.synthetic.generator import write_clinic_dataset

    if not (tmp_settings.synthetic_dir / "governed" / "customers.parquet").exists():
        write_clinic_dataset(seed=21, n_customers=60, n_treatments=120)
        run_standardization()
    from auraderm.experiment.registry import RunRegistry  # noqa: PLC0415

    if not RunRegistry().list_runs("xgb_conversion_demo"):
        from auraderm.ml.business import train_and_register  # noqa: PLC0415

        train_and_register(seed=42)
    yield


def _app() -> object:
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    ui = Path(__file__).resolve().parent.parent / "src" / "auraderm" / "ui" / "app.py"
    return AppTest.from_file(str(ui), default_timeout=120)


def test_ui_login_gate_blocks_anonymous():
    """未登录：只显示登录表单，不渲染任何业务页面。"""
    at = _app()
    at.run()
    assert not at.exception, f"登录页异常: {at.exception}"
    # 登录表单存在（账号选择 + 密码输入 + 登录按钮）
    assert at.selectbox
    assert at.text_input
    # 未出现业务页面标题（如经营驾驶舱）
    texts = " ".join(str(h.value) for h in at.header)
    assert "经营驾驶舱" not in texts


def test_ui_login_wrong_password():
    at = _app()
    at.run()
    # 填写错误密码并点击登录
    at.text_input[0].set_value("wrong")
    at.button[0].click()
    at.run()
    assert not at.exception
    # 仍停留在登录页（无业务标题）
    texts = " ".join(str(h.value) for h in at.header)
    assert "经营驾驶舱" not in texts


def _render(role_label: str) -> object:
    """预置登录态后渲染指定角色页面，返回 AppTest 实例。"""
    at = _app()
    at.session_state["auth"] = {"account": ACCOUNT_BY_ROLE[role_label],
                                "role": role_label, "name": "测试用户"}
    at.run()
    assert not at.exception, f"{role_label} 渲染异常: {at.exception}"
    return at


def test_ui_overview_role():
    at = _render("🏠 总览（管理者/全员）")
    assert not at.exception, f"总览页异常: {at.exception}"
    assert at.header  # 页面有标题


def test_ui_ops_role():
    at = _render("📋 运营/数据人员")
    assert not at.exception, f"运营页异常: {at.exception}"


def test_ui_manager_role():
    at = _render("💼 管理者")
    assert not at.exception, f"管理者页异常: {at.exception}"


def test_ui_consultant_role():
    at = _render("💬 咨询师/客服")
    assert not at.exception, f"咨询师页异常: {at.exception}"
    texts = " ".join(str(t.value) for t in at.warning)
    assert "合成客户" in texts


def test_ui_clinic_role():
    at = _render("🔬 医生/专业人员")
    assert not at.exception, f"医生页异常: {at.exception}"
    texts = " ".join(str(t.value) for t in at.warning)
    assert "不构成诊断" in texts or "复核" in texts


def test_ui_tech_role():
    at = _render("🛠️ 技术/IT")
    assert not at.exception, f"技术页异常: {at.exception}"
