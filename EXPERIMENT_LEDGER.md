# 实验总账索引

> **职责：** 本文件只保存实验索引与组合状态，不保存假设、冻结合同、变量、指标、运行结果、artifact/hash 明细或决策历史。
> **单实验权威来源：** `experiments/EXP-xxx.md`
> **跨实验研究规范：** `UNCERTAINTY_SAM2_FSS_RESEARCH_SPEC.md`
> **流程门禁：** `.agents/skills/manage-ufs-research/SKILL.md`

## 实验索引

| Experiment ID | 名称 | 当前状态 | 最终结论 | 权威文档 | 关键 Git SHA |
|---|---|---|---|---|---|
| `EXP-000` | SANSA Reference Baseline 与 Local Control 约定 | `DECIDED` | `ACCEPTED_BY_OWNER_ASSUMPTION`：接受论文 absolute reference，免除 standalone baseline/equivalence 重跑；候选实验仍须保留 matched `B0`。 | [`experiments/EXP-000.md`](experiments/EXP-000.md) | Upstream `f562b5642940e08a57e3da2608b804b99af3763b`; authority import `000d450` |
| `EXP-001` | AV-PMC Action-Value-Gated Post-Memory Feature Calibration | `DECIDED / DROP` | Frozen unconditional operator 有 headroom，但 learned spatial routing 未优于 generic controls；触发 Stage B hard-stop，Stage C 未启动，feature code 不合入 accepted branch。 | [`experiments/EXP-001.md`](experiments/EXP-001.md) | Stage A `7ab637758698ddb19fdacf6c17df1f09446bec26`; Stage B `d2e841baa5810b3f76ea12d17081bb0a36490c81`; Stage C `N/A` |
| `EXP-002` | Repair-Benefit-Routed Mask Post-Correction | `STAGE_A_COMPLETED / CONTRACT_PASS / STAGE_B_DEFERRED` | `PENDING / NOT_KEEP`：always-on 为负；oracle 仅有约 `+0.03` class-mIoU，因 CI 下界为正而按冻结规则通过，但 practical headroom 太小，当前不投入 router。 | [`experiments/EXP-002.md`](experiments/EXP-002.md) | Accepted parent `000d450`; formal `80607302a71fde8ab9e26f0558c4605a67c770b4`; decision `6c9fadb70f860718477554b85ab76bbb2bbf6f5c` |
| `EXP-003` | Query-Conditioned Leave-One-Out Support-Memory Selection | `DECIDED / DROP` | `DROP`：有效 Stage A evidence 未通过冻结的 B2S worst-decile 护栏；停止当前 selector 路线，feature code 不合入 accepted/main。 | [`experiments/EXP-003.md`](experiments/EXP-003.md) | Accepted parent `000d450`; manifest `286fe46`; original evaluator `89504a5`; superseded execution `c61354e`; formal `334497b64880f02c2399e29a7c222683d02efb48` |
| `EXP-004` | 局部原型条件语义 Residual | `DECIDED / DROP` | `DROP`：完整有效 evidence 未通过冻结的效果与 CI 门槛；局部原型没有证明优于全局原型和 generic residual，停止当前算子推进。 | [`experiments/EXP-004.md`](experiments/EXP-004.md) | Accepted parent `000d4507f16028871c58a4f17a59a038beb073d2`; implementation `a62ad1e2587b2210ed9275f79a61fa2fbddd6f7b`; execution `6ffc9f0e4be4ffa3f1920b75bd1e20716283b280` |

| `EXP-005` | 不确定性引导的 Support 图特征增强 | `DECIDED / DROP` | `DROP`：三数据集均未通过预设效果与配对 CI 门槛；G1 与均匀/打乱权重几乎一致，可靠性对应关系未获支持。 | [`experiments/EXP-005.md`](experiments/EXP-005.md) | Implementation/execution `256662e0241863fe749e9fef8bf3dcad93723bd0`。 |
| `EXP-006` | SANSA 测试时梯度自提示细化 | `PROPOSED` | 待验证 | [`experiments/EXP-006.md`](experiments/EXP-006.md) | Parent `964f989`; SANSA reference import `000d450`; historical MTP `219ac83` |
| `EXP-007` | SAM2-Small 与 Large 的 SANSA 训练成本对比 | `COST_BENCHMARK_COMPLETED` | Small 显著降低 adapter 训练成本；Large FP32 5-shot OOM。建议作为低成本迭代候选，未做精度评价或完整训练。 | [`experiments/EXP-007.md`](experiments/EXP-007.md) | Preparation `439713a`; execution `dd3576e` |
| `EXP-008` | Small COCO＋ADE20K generalist 训练 | `TRAINING_COMPLETED / EVALUATED` | 5 epochs 完成。1/5-shot mIoU：FSS-1000 85.20/86.55%，Pascal-Part 31.92/34.72%，PACO-Part 23.10/24.68%，COCO-20i 66.33/70.14%，LVIS-92i 27.88/31.65%。 | [`experiments/EXP-008.md`](experiments/EXP-008.md) | Execution `15e7083`; upstream `f562b56` |
| `EXP-009` | 支持示例条件下的候选粒度对齐 | `PILOT_EVALUATED` | PACO-Part fold 0、1-shot 基线 22.32% 已复现，四组严格配对。area/nesting/both mIoU 22.28/22.28/22.23%，改错均多于改对 | [设计与交接](experiments/EXP-009.md) | Execution `6b56416`; audit `6d8fa4b` |
| `EXP-010` | 支持条件候选评分与粒度对照 | `ROUND2_EVALUATED / FULL_EVAL_PROPOSED` | B + 面积在四个子集最好；待全量评估 | [实验记录](experiments/EXP-010.md) | Result `b18b008` |
| `EXP-011` | 支持条件的候选差异区域比较 | `PROPOSED` | 待机制验证 | [实验思路](experiments/EXP-011.md) | Parent `d8a7b95` |
| `EXP-012` | 支持掩码控制的跨图整体与部件分割 | `PILOT_EVALUATED` | 普通续训为主对照，成对采样未提高双成功 | [实验记录](experiments/EXP-012.md) | Execution `b3735a4` |
| `EXP-013` | DBT 支持条件有向边界迁移 | `A_COMPLETE` | 部件互换 Oracle 16/250，仅可恢复 7 组，建议先查定位与网格损失 | [实验方案与交接](experiments/EXP-013.md) | Execution `f9e3a72` |
| EXP-014 | GF-SAM + SAM2-Small | B2+C_COMPLETE | 142/181 次为并集破坏，优先评估支持条件区域合并 | [第一阶段](experiments/EXP-014-stage1.md) · [第二阶段](experiments/EXP-014-stage2.md) · [实验记录](experiments/EXP-014.md) | B2 7e93208 / C c538e7e |
| EXP-015 | 支持条件候选差异区域推理 | V2 COMPLETE | H3r 与三步 H5-pair 互换 18、15 组，均过外测参考，配对独立贡献待确认 | [V1](experiments/EXP-015.md) · [V2](experiments/EXP-015-v2.md) | V2 d79c1cc / a7c6dc8 / b116019 |
| EXP-016 | 同图对支持切换的稠密对应 | FULL 1-SHOT COMPLETE | M1 Mix 四项均升，M7 Mix 仅 PACO 领先 M1 Mix | [首轮](experiments/EXP-016.md) · [V2](experiments/EXP-016-v2.md) · [全量](experiments/EXP-016-full.md) | 54ad601 / d62c34e |
| EXP-017 | M1 Mix 范围提示与支持条件覆盖验证 | V2 COMPLETE / REVISE | 保留 V0，V5 提高互换 IoU 和三级成功，双成功未稳定提高，未启动外测 | [首轮](experiments/EXP-017.md) · [V2](experiments/EXP-017-v2.md) | 9a92c24 / 4be96eb / 9a3ed98 |
| EXP-018 | M1 + MIX 训练数据构建与采样 | STAGE 2 + EXTRA COMPLETE | seed 0 下 D3 三个部件集居首，D1 的 FSS 最高，后续暂定 seed 0 | [第一阶段](experiments/EXP-018.md) · [第二阶段](experiments/EXP-018-stage2.md) · [补测](experiments/EXP-018-extra.md) | 3306cc5 / f634d44 / b42cfe4 |
| EXP-019 | 跨图对应与提示生成的公平消融 | V2 COMPLETE | M1 跨域改善，动态门控独立贡献未获支持。MIX 对四阈值 12 项正增益，D3 暂用 M1 + G7，保留 G5 参照。G7 对双阈值四集均增，端到端比 G5 快 6.3% | [关键判断](experiments/EXP-019-findings.md) · [数据表](experiments/EXP-019-miou.csv) · [V2](experiments/EXP-019-v2.md) · [方案](experiments/EXP-019.md) · [结果](experiments/EXP-019-run.md) | 7f137ac / 746f03c / c5f412c / 95deeaf / c3f98ab |
| EXP-020 | 支持粒度跨图迁移与生成上限 | STAGE 4 COMPLETE | Support 对同生成器 Fixed 三部件均值 +2.50，FSS +3.25 但仍低于 G7 1.19。父区无部件增量，保护未达标 | [阶段四](experiments/EXP-020-full4b.csv) · [阶段三](experiments/EXP-020-full3.csv) · [报告](experiments/EXP-020.md) · [V2 表](experiments/EXP-020-V2.csv) | 0d23bff / f07ccc1 / 34a1a9f / 64ff0eb / 885a83b / 7acd46c / 377a34e |
