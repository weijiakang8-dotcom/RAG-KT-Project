"""UI 冒烟测试：用 Streamlit AppTest 渲染全部角色页面，断言无异常（无头）。

覆盖：6 个角色入口 × 各自页面（经营驾驶舱/数据体检/经营分析/客户跟进/皮肤评估/系统中心）。
需要合成数据与转换模型就绪（autouse fixture 保证）。
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.smoke


@pytest.fixture(autouse=True)
def _env_ready(tmp_settings):
    """确保合成数据/治理事实层/转换模型/影像模型摘要就绪。"""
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


def _render(role_label: str) -> object:
    """渲染指定角色入口的初始页面，返回 AppTest 实例。"""
    from streamlit.testing.v1 import AppTest

    ui = __import__("pathlib").Path(__file__).resolve().parent.parent / "src" / "auraderm" / "ui" / "app.py"
    at = AppTest.from_file(str(ui), default_timeout=120)
    at.run()
    assert not at.exception, f"初始渲染异常: {at.exception}"
    # 切换到目标角色
    roles = at.sidebar.radio
    for radio in roles:
        if radio.label == "选择你的角色":
            radio.set_value(role_label)
            break
    at.run()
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
    # 页面包含合成演示警告
    texts = " ".join(str(t.value) for t in at.warning)
    assert "合成客户" in texts


def test_ui_clinic_role():
    at = _render("🔬 医生/专业人员")
    assert not at.exception, f"医生页异常: {at.exception}"
    # 医学免责声明在页面上
    texts = " ".join(str(t.value) for t in at.warning)
    assert "不构成诊断" in texts or "复核" in texts


def test_ui_tech_role():
    at = _render("🛠️ 技术/IT")
    assert not at.exception, f"技术页异常: {at.exception}"
