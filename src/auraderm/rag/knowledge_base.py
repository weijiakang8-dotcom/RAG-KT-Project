"""RAG 知识库构建：从平台资产抽取可检索语料（chunk + 元数据）。

语料来源（全部本地、无外部下载）：
- canonical 数据模型（字段/枚举/脱敏）
- 数据治理规则（23 条质量规则说明）
- 业务指标定义（指标公式与含义）
- 平台文档（合规边界/模型卡/数据卡/限制）
- 常见数据质量问题与处理
- 角色工作流说明
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from auraderm.config import get_settings


def _hash(text: str, title: str) -> str:
    return hashlib.md5(f"{title}{text}".encode()).hexdigest()[:12]


def build_knowledge_base(out_dir: Path | None = None) -> tuple[list[dict], dict]:
    """构建知识库条目列表 [(id, title, content, source, type)] 与统计。"""
    entries: list[dict] = []

    def add(title: str, content: str, source: str, type_: str) -> None:
        entries.append({"id": _hash(content, title), "title": title, "content": content,
                        "source": source, "type": type_})

    # 1) canonical 数据模型字段（含中文别名，提升中文检索命中）
    from auraderm.canonical.model import ENTITIES  # noqa: PLC0415
    from auraderm.ingest.service import FIELD_ALIASES  # noqa: PLC0415

    aliases = FIELD_ALIASES.get
    for name, e in ENTITIES.items():
        for col in e.columns:
            cn = [a for a in aliases(name, {}).get(col.name, []) if "\u4e00" <= a[0] <= "\u9fff"]
            title = f"{name}.{col.name}" + (f"（{'、'.join(cn[:3])}）" if cn else "")
            parts = [f"字段 {col.name}（{col.dtype}）", f"所属实体：{name}"]
            if col.required:
                parts.append("必填")
            if col.pk:
                parts.append("主键")
            if col.fk:
                parts.append(f"外键引用：{col.fk}")
            if col.enum:
                parts.append("合法取值：" + "、".join(col.enum))
            if col.mask:
                parts.append(f"脱敏规则：{col.mask}")
            add(title, "；".join(parts), "canonical_data_model", "数据字典")

    # 2) 数据治理规则
    rules_path = (Path(__file__).resolve().parents[2] / "auraderm" / "resources"
                  / "quality_rules" / "clinic_canonical.json")
    if rules_path.exists():
        rules = json.loads(rules_path.read_text(encoding="utf-8"))
        for r in rules:
            add(f"规则 {r.get('id', r.get('rule_id'))}", (
                f"{r.get('description', '')} 严重度：{r.get('severity')}。"
                f"检测：{r.get('suggestion', '')}"),
                "quality_rules", "数据治理规则")

    # 3) 业务指标定义
    from auraderm.llm.instruction_data import METRIC_DEFS, TERM_EXPLAIN  # noqa: PLC0415

    for _key, (name, explain) in METRIC_DEFS.items():
        add(f"指标 {name}", f"{name}：{explain}", "metrics", "指标定义")
    for term, explain in TERM_EXPLAIN.items():
        add(f"术语 {term}", explain, "metrics", "指标定义")

    # 4) 平台文档（合规/模型卡/数据卡/限制/工作流）——大小写不敏感查找（mac 与 Linux CI 一致）
    s = get_settings()
    docs_dir = Path(__file__).resolve().parents[3] / "docs"
    doc_map = {
        "compliance.md": ("医疗安全与合规边界", "合规边界"),
        "model_card.md": ("模型卡", "模型限制"),
        "limitations.md": ("已知限制与未验证项", "平台限制"),
        "role_workflows.md": ("角色工作流", "使用说明"),
    }

    def _find_doc(fname: str) -> Path | None:
        candidates = [docs_dir / fname, s.root_dir / "docs" / fname]
        for c in candidates:
            if c.exists():
                return c
        # 大小写不敏感兜底（git 中可能存在 MODEL_CARD.md 等大写变体）
        for d in {docs_dir, s.root_dir / "docs"}:
            if d.exists():
                for cand in d.iterdir():
                    if cand.name.lower() == fname.lower():
                        return cand
        return None

    for fname, (title, type_) in doc_map.items():
        p = _find_doc(fname)
        if p is not None:
            text = p.read_text(encoding="utf-8")
            # 模型卡：表格数值行生成结构化条目（跳过表头/分隔行）
            if fname == "model_card.md":
                header_cells: list[str] = []
                for line in text.splitlines():
                    ls = line.strip()
                    if "|" not in ls or "| ---" in ls:
                        continue
                    cells = [c.strip() for c in ls.strip("|").split("|")]
                    if "实验" in cells[0] or "模型" in cells[0] or "项" in cells[0]:
                        header_cells = cells  # 表头：列名
                        continue
                    if not header_cells or len(cells) < 2:
                        continue
                    if not any(c and (c[0].isdigit() or c[0] in "+-") for c in cells[1:]):
                        continue
                    name = cells[0][:30]
                    # 列名=值 拼接（如 "AUC=0.9552"），提升数字类问题匹配
                    kv = []
                    for i, c in enumerate(cells[1:], start=1):
                        if not c:
                            continue
                        col = header_cells[i] if i < len(header_cells) else ""
                        kv.append(f"{col} {c}".strip() if col else c)
                    add(f"模型卡指标行：{name}", f"【模型卡】{name}：" + "，".join(kv),
                        f"docs/{fname}", "模型卡指标行")
            # 按段落切分（>2 行的段落），chunk 前缀加文档标题提升关键词匹配
            chunks = [c.strip() for c in text.split("\n\n") if len(c.strip()) > 40]
            for i, chunk in enumerate(chunks):
                add(f"{title}#{i}", f"【{title}】{chunk}", f"docs/{fname}", type_)

    # 5) 常见数据质量问题
    qa_cases = [
        ("客户编号重复", "客户主键重复会导致统计与关联错乱，建议合并重复档案并保留最新版本。"),
        ("电话信息缺失", "电话缺失会导致跟进失效，建议补齐或标记为失联。"),
        ("年龄超出合理范围", "年龄出现 0-120 外取值多为录入口径问题，建议修正并校验。"),
        ("到诊早于预约", "到诊时间早于预约时间属于时间逻辑冲突，建议统一录入口径。"),
        ("同意状态不规范", "同意状态应标准化为 granted/withdrawn/pending。"),
        ("敏感信息残留", "检出电话号码等 PII，需按掩码规则脱敏后再进入事实层。"),
    ]
    for title, content in qa_cases:
        add(f"质量问题：{title}", content, "quality_faq", "质量问题")

    # 6) 角色工作流要点
    wf = [
        ("数据运营如何做一次治理", "选择业务数据→运行体检→查看问题清单→一键修复→复检对比→导出报告。"),
        ("客服如何跟进客户", "查看客户画像/到诊/复诊/满意度，生成跟进建议（仅合成演示，需人工审核）。"),
        ("医生如何使用皮肤评估", "上传皮肤镜图像→获得风险概率与档位→专业人员复核（非诊断，仅皮肤镜域）。"),
    ]
    for title, content in wf:
        add(title, content, "role_workflows", "使用说明")

    stats = {"n_entries": len(entries),
             "by_type": {t: sum(1 for e in entries if e["type"] == t) for t in
                         {e["type"] for e in entries}}}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"knowledge_base_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        with open(p, "w", encoding="utf-8") as fh:
            for e in entries:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
        (out_dir / "knowledge_base_latest.jsonl").write_text(
            p.read_text(encoding="utf-8"), encoding="utf-8")
        stats["path"] = str(p)
    return entries, stats


def load_knowledge_base(latest: bool = True) -> list[dict]:
    """加载知识库（优先 latest，否则重新构建）。"""
    s = get_settings()
    p = s.experiments_dir / "rag" / ("knowledge_base_latest.jsonl"
                                     if latest else "knowledge_base.jsonl")
    if p.exists():
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    entries, _ = build_knowledge_base()
    return entries


if __name__ == "__main__":
    import sys

    s = get_settings()
    entries, stats = build_knowledge_base(out_dir=s.experiments_dir / "rag")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    sys.exit(0)
