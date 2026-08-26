# Canonical 医美业务数据模型

> Schema 版本：**2.0.0**｜实现：`src/auraderm/canonical/model.py`｜生成器：`src/auraderm/synthetic/generator.py`

## 1. 设计原则

1. **匿名化优先**：客户主档仅保留匿名 ID；年龄以区间（age_group）、金额以区间（price_band）表达；
2. **隐私友好**：姓名/电话为合成演示数据，治理层统一掩码（`MASK_*`），姓名不进入事实层；
3. **引用完整**：全部外键关系显式声明，供治理引擎做孤儿检测；
4. **可审计**：`data_quality_issues` 实体记录每次治理发现的问题（类型/严重度/状态/修复记录）；
5. **synthetic 标记强制保留**：所有合成表在 manifest 与接口层标注 `synthetic=true`。

## 2. 实体与字段

### customers（客户/患者主档）
| 列 | 类型 | 必填 | 约束 | 说明 |
| --- | --- | --- | --- | --- |
| customer_id | str | ✔ | PK | 匿名 ID（C 前缀） |
| age | int | | 0–120 | 治理演示用；异常值检测 |
| age_group | str | | 18-25/26-35/36-45/46-55/56+ | 由 age 派生（隐私友好） |
| gender | str | ✔ | female/male/unknown | |
| city | str | ✔ | | 地区 |
| source_channel | str | ✔ | 微信/电话/到店/老客转介绍/大众点评/小红书 | 来源渠道 |
| first_consult_date | date | ✔ | | 首次咨询时间 |
| consent_status | str | ✔ | granted/withdrawn/pending | 同意状态 |
| phone | str | | | 治理后掩码 |

### appointments（预约）
| 列 | 类型 | 必填 | 约束 | 说明 |
| --- | --- | --- | --- | --- |
| appointment_id | str | ✔ | PK | |
| customer_id | str | ✔ | FK→customers | |
| scheduled_time | datetime | ✔ | | 预约时间 |
| arrival_time | datetime | | ≥ scheduled_time | 到诊时间（时间逻辑检查） |
| status | str | ✔ | scheduled/arrived/noshow/cancelled | |
| consultant_id | str | ✔ | FK→staff | 咨询师 |
| clinic | str | ✔ | 滨江店/城西店/旗舰店 | 门店 |
| department | str | ✔ | 六科室枚举 | |
| source | str | ✔ | 微信小程序/电话/到店/第三方平台 | 预约来源 |

### consultations（咨询）
| 列 | 类型 | 必填 | 约束 | 说明 |
| --- | --- | --- | --- | --- |
| consultation_id | str | ✔ | PK | |
| customer_id | str | ✔ | FK→customers | |
| appointment_id | str | | FK→appointments（可空） | |
| consult_date | date | ✔ | | |
| consult_type | str | ✔ | 初诊/复诊/术后随访/远程 | |
| focus_area | str | ✔ | 面部/眼部/鼻部/皮肤/毛发/形体 | 关注部位 |
| need_tags | str | | 逗号分隔需求标签 | 祛斑/抗衰/除皱/填充… |
| risk_flags | str | | 妊娠期/光敏体质/瘢痕体质… | 风险提示（非诊断） |
| result | str | ✔ | recommended/pending/declined/postponed | 咨询结果 |
| converted | bool | ✔ | | 是否转化 |

### treatments（治疗/项目）
| 列 | 类型 | 必填 | 约束 | 说明 |
| --- | --- | --- | --- | --- |
| treatment_id | str | ✔ | PK | |
| customer_id | str | ✔ | FK→customers | |
| consultation_id | str | | FK→consultations（可空） | |
| treatment_type | str | ✔ | 9 类 canonical 项目 | 项目类型 |
| body_area | str | ✔ | 面部/颈部/手部/躯干/四肢 | 治疗部位 |
| treatment_date | date | ✔ | | |
| practitioner_id | str | ✔ | FK→staff | 医生/操作人员 |
| course_info | str | | 疗程信息 | 单次/3 次疗程第 N 次… |
| price_band | str | ✔ | <1k/1k-5k/5k-15k/15k+ | 价格区间（隐私友好） |
| status | str | ✔ | completed/scheduled/cancelled/pending | |

### follow_ups（随访）
| 列 | 类型 | 必填 | 约束 | 说明 |
| --- | --- | --- | --- | --- |
| followup_id | str | ✔ | PK | |
| customer_id | str | ✔ | FK→customers | |
| treatment_id | str | | FK→treatments（可空） | |
| followup_date | date | ✔ | ≥ 关联治疗时间 | 时间逻辑检查 |
| revisit | bool | ✔ | | 是否复诊 |
| satisfaction | int | | 1–5 | 满意度 |
| adverse_flag | bool | ✔ | | 不良反应/风险标记 |
| result_status | str | ✔ | recovered/improved/unchanged/worsened/unknown | 结果状态 |

### data_quality_issues（问题台账，治理引擎写入）
| 列 | 类型 | 约束 | 说明 |
| --- | --- | --- | --- |
| issue_id | str | PK | run 级唯一 |
| source / table_name / field | str | | 问题定位 |
| issue_type | str | missing/duplicate/pk_conflict/fk_orphan/type/range/outlier/category/date/time_logic/pii | |
| severity | str | high/medium/low | |
| status | str | open/fixing/fixed/ignored | 修复状态 |
| discovered_at | datetime | | 发现时间 |
| fix_record | str | | 修复记录 |

## 3. 实体关系（ER）

```mermaid
erDiagram
    CUSTOMERS ||--o{ APPOINTMENTS : "1:N"
    CUSTOMERS ||--o{ CONSULTATIONS : "1:N"
    CUSTOMERS ||--o{ TREATMENTS : "1:N"
    CUSTOMERS ||--o{ FOLLOW_UPS : "1:N"
    APPOINTMENTS ||--o| CONSULTATIONS : "0..1"
    CONSULTATIONS ||--o{ TREATMENTS : "0..N"
    TREATMENTS ||--o{ FOLLOW_UPS : "0..N"
    STAFF ||--o{ APPOINTMENTS : "consultant"
    STAFF ||--o{ TREATMENTS : "practitioner"
    CUSTOMERS { string customer_id PK
                string age_group
                string gender
                string consent_status }
    APPOINTMENTS { string appointment_id PK
                   string customer_id FK
                   string status }
    CONSULTATIONS { string consultation_id PK
                    string customer_id FK
                    boolean converted }
    TREATMENTS { string treatment_id PK
                 string customer_id FK
                 string price_band }
    FOLLOW_UPS { string followup_id PK
                 boolean revisit
                 integer satisfaction }
```

## 4. 主外键清单

| 外键 | 引用 | 类型 |
| --- | --- | --- |
| appointments.customer_id | customers.customer_id | N:1 |
| consultations.customer_id / appointment_id | customers / appointments | N:1 / N:1(可空) |
| treatments.customer_id / consultation_id | customers / consultations | N:1 / N:1(可空) |
| follow_ups.customer_id / treatment_id | customers / treatments | N:1 / N:1(可空) |
| appointments.consultant_id / treatments.practitioner_id | staff.staff_id | N:1 |

## 5. 数据生成与版本

- `auraderm synth`：生成 raw 表（注入缺陷）+ manifest（`synthetic=true`、schema_version、seed、注入配置）；
- `auraderm govern`：修复为 canonical 事实层（data/synthetic/governed/*.parquet）+ 质量 run 快照；
- 版本登记：`data/manifests/versions.json`（防覆盖）+ 审计日志 `audit.jsonl`。
