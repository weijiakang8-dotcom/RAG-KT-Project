# 数据集验证报告（2026-08-25，运行时快照）

## dermamnist_c（真实）
| 项 | 值 |
| --- | --- |
| corrected npz | train 8215 / val 573 / test 1227，28×28×3 uint8 |
| original npz | train 7007 / val 1003 / test 2005 |
| extended npz | train 10015 / val 193 / test 1511 |
| 7 类分布 | nv 66.9% / mel 11.1% / bkl 11.0% / bcc 5.1% / akiec 3.3% / vasc 1.4% / df 1.1% |
| 二元恶性 | 1954 (19.5%) vs 良性 8061 (80.5%)，不平衡 1:4.1 |
| 元数据 CSV | 10015 行；image_id 唯一；lesion_id 7470 个（同病灶多图） |
| 泄漏审计 | **0/7470 病灶跨 split**（官方 split 病灶级无泄漏） |
| age 缺失 | 57 (0.57%)，范围 0–85 |
| 制品差异 | npz split (8215/573/1227) 与 CSV split (8208/575/1232) 计数微差（同源不同制品，已记录） |

## ham10000（真实）
| 项 | 值 |
| --- | --- |
| parquet | 7818 行；image=dict(bytes+path ISIC_xxxxx.jpg)，label 为二元（1: 6705 / 0: 1113） |
| 修正标签 join | 7818/7818 全部命中 corrected CSV（按 image_id） |
| 用途 | 分辨率消融（28 vs 224，同一批图像） |

## 版本与许可
- versions.json：dermamnist_c@2024-06-11（CC BY-NC 4.0）、fitzpatrick17k_atlas@2024-08（研究用途）、ham10000@2018-11-02（CC BY-NC 4.0）
- 逐文件 SHA256 已登记；`auraderm verify` 全量通过
