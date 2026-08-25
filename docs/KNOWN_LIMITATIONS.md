# 已知限制与未验证项（Known Limitations）

> 诚实工程原则：所有无法验证的内容明确标注，不把"未验证"包装成"已验证"。

## 一、数据与模型

1. **分辨率**：主实验输入为 28×28（DermaMNIST-C 官方形态），信息量有限；224×224 消融用 HAM10000 全分辨率子集（7,818 张，与主实验同源标签），是子集内对比而非全量对比；
2. **域差异**：训练域为皮肤镜图像；外部验证域为临床照片（Fitzpatrick17k atlas）——存在显著域差，外部指标可能明显低于训练分布内指标，这是模型适用边界的实证；
3. **公平性**：Fitzpatrick 肤色 V/VI 型样本占比低（约 13%），分组指标置信区间较宽；结论仅用于审计展示；
4. **泄漏**：DermaMNIST-C 官方 split 为图像级（无 patient_id 字段）；同病灶多图跨 split 情况通过 lesion_id 审计并记录（HAM10000 已知存在同病灶多图）；
5. **样本量**：少数类（vasc 142 / df 115）样本极少，相关结论稳定性有限；
6. **atlas 图像**：3,905 张中 18 张（0.46%）源 URL 失效无法下载（已记录日志）；dermaamin.com 主源已暂停服务，Google Drive 官方副本在本网络不可达——Fitzpatrick17k 全量 16,577 张不可完整获取，本仓库使用 atlas 子集并如实说明。

## 二、工程与交付

| 项 | 状态 | 说明 |
| --- | --- | --- |
| Docker 镜像构建 | **未验证** | 本地 Docker daemon 未运行；Dockerfile/compose 按最佳实践编写 |
| Docker compose 启动 | **未验证** | 同上 |
| GitHub Actions CI | **未验证** | 配置按官方规范编写（checkout@v5 + setup-uv 固定 SHA）；推送尝试见交付说明 |
| 公网 Demo | **未部署** | 无云资源；提供本地一键演示 |
| LLM 增强 | **部分验证** | 降级路径（无 key/网络失败）有单测覆盖；未对具体供应商实测 |
| MPS 训练 | 已验证 | Apple M1 + torch 2.13 MPS 训练与推理正常 |
| 真实数据下载 | 已验证 | DermaMNIST-C/HAM10000/atlas 子集全部下载并校验通过 |

## 三、合规边界（非限制，而是设计约束）

- 预测不是诊断；不面向患者；需专业人员复核；
- 合成数据指标不代表真实机构；
- 原始数据不随仓库分发。

## 四、环境特有问题：iCloud/File Provider 托管目录卡顿（本机实测）

**现象**：项目位于 `~/Desktop`（macOS iCloud 桌面与文稿同步目录），当磁盘高水位
（本机数据卷一度 96%）时，系统 File Provider 会把大文件（如 `libtorch_cpu.dylib`、
scipy 扩展）蒸发为占位符，进程 mmap/import 时挂起等待物化，表现为"import torch 卡死"。

**解决方案（已在本机验证）**：

```bash
# 1) 把 venv 建到 iCloud 同步范围之外
uv venv ~/.venv-auraderm --python 3.12
uv pip install --python ~/.venv-auraderm/bin/python -e ".[dev]"

# 2) 所有命令使用该解释器
PY=~/.venv-auraderm/bin/python ./scripts/run_demo.sh
PYTHONPATH=src ~/.venv-auraderm/bin/python -m auraderm.cli train ...

# 3) uv 用户也可设置环境变量，让 uv run/sync 使用外部 venv
export UV_PROJECT_ENVIRONMENT=~/.venv-auraderm
```

另注（本机实测的环境修复）：
1. `uv pip install` 后的 xgboost 需要 `libomp.dylib`：将
   `~/.venv-auraderm/lib/python3.12/site-packages/torch/lib/libomp.dylib`
   复制到 uv python 的 lib 目录（`~/.local/share/uv/python/<ver>/lib/`）；
2. **torch 与 xgboost 的 libomp 冲突**：两者各加载一份 libomp 时，
   xgboost 训练段错误（`pthread_mutex_init: Invalid argument`）。
   修复（一次性）：
   ```bash
   XGB=~/.venv-auraderm/lib/python3.12/site-packages/xgboost/lib/libxgboost.dylib
   OMP=~/.venv-auraderm/lib/python3.12/site-packages/torch/lib/libomp.dylib
   install_name_tool -change @rpath/libomp.dylib "$OMP" "$XGB"
   codesign -f -s - "$XGB"
   ```
3. torch 2.13（本机版本）的跨维度广播行为异常（3D-4D 减法错误前置 batch 维）：
   本项目代码已全部改为逐通道标量运算规避（见 `ml/train.py::_ImageDataset`）。

**影响**：仅影响本机（iCloud 场景 + 特定 torch 构建）；普通部署无此问题。
