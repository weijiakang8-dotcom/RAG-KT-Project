# data/

本目录存放数据（**不提交 git**，许可证与体积原因）。真实/合成边界见
[docs/DATA_CARD.md](../docs/DATA_CARD.md) 与 [docs/DATASET_RESEARCH.md](../docs/DATASET_RESEARCH.md)。

## 布局

```text
data/
├── ASSIST2009/                  # 旧 RAG-KT 项目数据（保留，历史证据）
├── raw/                         # 真实公开数据（不提交）
│   ├── dermamnist_c/            #   DermaMNIST-C 2024（npz + 元数据 CSV）
│   ├── fitzpatrick17k_atlas/    #   Fitzpatrick17k 元数据 + atlas 图像（md5 校验）
│   └── ham10000/                #   HAM10000 全分辨率 parquet
├── synthetic/                   # 合成演示数据（提交生成器与 manifest，不提交大文件）
│   ├── raw/                     #   带缺陷的原始表（CSV）
│   ├── governed/                #   修复后事实层（parquet）
│   └── manifest.json            #   synthetic=true 标记、种子、注入配置
├── governed/                    # 治理后产物（真实数据元数据表 + 画像 + 质量报告历史）
├── dictionaries/                # 数据字典（JSON/MD，派生统计，可提交）
├── manifests/                   # 版本登记、SHA256、审计日志（可提交）
└── uploads/                     # 工作台上传的数据集（本地）
```

## 获取真实数据

```bash
.venv/bin/python -m auraderm.cli download   # 幂等 + 校验 + 版本登记
.venv/bin/python -m auraderm.cli verify     # 全量完整性校验
```

下载脚本：`src/auraderm/data/download.py`；权威校验与版本：
`data/manifests/versions.json`（逐文件 SHA256/md5 + 来源 + 许可）。

## 旧数据（保留）

`ASSIST2009/` 为原 RAG-KT 项目数据（SHA256 见 `SHA256SUMS`），仅作历史证据保留，
新项目不读取。原下载脚本归档于 `legacy/rag_kt_v1/scripts/`。
