# 已知限制与未验证项（Limitations）

> 详细版见 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)（v1）。本文为平台 v2 汇总。

## 1. 数据与模型限制

1. 影像模型：28×28 训练域、皮肤镜单一模态；**跨域（临床照片）泛化失败已实证**（AUC≈0.52）；
2. 深肤色样本占比低（V/VI 型约 13%），公平性结论置信区间宽；
3. 少数类（df/vasc）样本极少，误分类相关结论不稳定；
4. 元数据基线含 dx_type 泄漏风险（已识别并排除）；
5. 无公开可下载的医美机构运营/转化/复诊真实数据 → 业务预测为**合成演示**，无真实信号（AUC≈0.48 属预期）；
6. Fitzpatrick17k dermaamin 主源已停服、Drive 不可达：仅 atlas 子集 3,887 张可用（18 张失效已记录）。

## 2. 工程未验证项

| 项 | 状态 |
| --- | --- |
| Docker 镜像构建/compose | **未验证**（本地 daemon 未运行） |
| GitHub Actions 远端执行 | **未验证**（配置按规范编写） |
| 公网 Demo | 未部署（无云资源；本地一键 demo 替代） |
| 真实 LLM 供应商对接 | 未实测（降级路径有单测） |
| 标签治理消融 3 seeds | 已完成：0.8935 ± 0.0040（vs 修正标签 0.9552 ± 0.0054，+0.062） |

## 3. 环境特有问题（本机）

1. **iCloud File Provider 蒸发**：项目在 `~/Desktop` 同步目录，磁盘高水位时大文件
   （libtorch/scipy dylib）被蒸发导致 import 挂起 → 使用 `~/.venv-auraderm`（venv 迁出）
   + `~/auraderm-runtime`（运行副本）解决；
2. **torch 2.13 广播异常**：3D-4D 减法错误前置 batch 维 → 代码统一逐通道标量运算；
3. **torch+xgboost 双 libomp 段错误** → `install_name_tool` 统一 libomp 依赖（一次性修复）。

## 4. 合规边界（设计约束，非缺陷）

- 预测不是诊断；需专业人员复核；合成数据不冒充真实；原始数据不随仓库分发。
