"""数据字典生成：列级统计、类型、缺失、示例值与业务说明。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from auraderm.config import get_settings


def build_data_dictionary(df: pd.DataFrame, dataset_name: str,
                          descriptions: dict[str, str] | None = None,
                          out_dir: Path | None = None) -> pd.DataFrame:
    """生成数据字典表：column / dtype / n / n_unique / n_missing / missing_rate /
    min / max / top_values / description。

    返回字典 DataFrame，并（可选）落盘 parquet + json + markdown。
    """
    descriptions = descriptions or {}
    rows = []
    for col in df.columns:
        s = df[col]
        nunique = int(s.nunique(dropna=True)) if len(s) else 0
        missing = int(s.isna().sum())
        numeric = pd.api.types.is_numeric_dtype(s)
        top = ""
        if nunique <= 12 and len(s):
            vc = s.dropna().astype(str).value_counts()
            top = "; ".join(f"{k}({v})" for k, v in vc.head(6).items())
        elif nunique > 12 and len(s):
            top = "; ".join(str(v) for v in s.dropna().astype(str).unique()[:3])
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "n": len(s),
            "n_unique": nunique,
            "n_missing": missing,
            "missing_rate": round(missing / len(s), 4) if len(s) else 0.0,
            "min": round(float(s.min()), 4) if numeric and s.notna().any() else None,
            "max": round(float(s.max()), 4) if numeric and s.notna().any() else None,
            "top_values": top,
            "description": descriptions.get(col, ""),
        })
    dic = pd.DataFrame(rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        base = out_dir / f"{dataset_name}_dictionary"
        dic.to_parquet(base.with_suffix(".parquet"), index=False)
        dic.to_json(base.with_suffix(".json"), orient="records", force_ascii=False, indent=2)
        md = ["# 数据字典", "", f"数据集：`{dataset_name}`", "", "| 列 | 类型 | 非空 | 唯一值 | 缺失率 | 最小值 | 最大值 | 示例 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in dic.itertuples(index=False):
            md.append(f"| {r.column} | {r.dtype} | {r.n - r.n_missing} | {r.n_unique} | {r.missing_rate:.2%} "
                      f"| {r.min if r.min is not None else '-'} | {r.max if r.max is not None else '-'} | {r.top_values[:60]} |")
        (out_dir / f"{dataset_name}_dictionary.md").write_text("\n".join(md), encoding="utf-8")
    return dic


def load_dictionary(dataset_name: str) -> list[dict]:
    """读取已生成的字典 JSON。"""
    p = get_settings().dictionary_dir / f"{dataset_name}_dictionary.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))
