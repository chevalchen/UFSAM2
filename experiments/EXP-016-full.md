# EXP-016 V2 四数据集完整 1-shot 测评

沿用 [V2](EXP-016-v2.md) 的 5ef23dc 分支状态和试跑 5a1fb4d。固定 seed 0 的 r1 M1 和 M7，B0/B4/Mix，预选代表 M7 Mix，M1 Mix 为必要对照。GF-SAM 采用 EXP-014 的 DINOv2-L 与 SAM2-Small。全量重算包含抽查部分，不按外测改选版本。M1、M7 均用 PACO 人工部件监督，与免训练 GF 的差距包含监督影响。

## 运行前约定

PASCAL-Part 8459、PACO-Part 10000、FSS-1000 2400 由 C2 清单按原折顺序重放，逐例验证身份和张量摘要，复用对应 GF 交并，每折首例重算 GF。PartImageNet 14256 条完全按 EXP-007 的 episodes-1.jsonl，使用有效部件并集外接框，同时跑 GF。共 35,115 个图对任务。逐折按前景类别累计交并后计算类平均 mIoU，FB-IoU 用该折背景与前景累计交并，两个四折集均等权平均折指标。保留所有类别和所有合法重复样本。只做 1-shot。

TianLab2 双 RTX 3090，每卡先开三个常驻进程，按折或 396 条的 PartImageNet 连续分片领取任务。折内用单一线程顺序取样，提前准备下一个图对。预测共用同对特征，六个训练版本的二值交并合批计算。每片首条及所有抽查样本与原评价器核对。全部 640 条抽查还要与历史输入、七版本交并逐项核对。保留 FP32 和原分辨率。输出目录与旧实验隔离，原始日志、逐例结果和权重只放服务器。检查完成片哈希与完整顺序后再汇总。

## 全量运行 full1

运行快照 54ad601，TianLab2 仓库 /data6/chensq/UFSAM2，命令 bash experiment_worktrees/exp016-full1/scripts/full016.bash full1 experiment_worktrees/exp016-full1 full。2026-12-14 18:20（北京时间）开始，产物根 exp016_artifacts/full1。调度进程 1403701，卡 0 上为 1404159、1404226、1404853，卡 1 上为 1404189、1404565、1404921。每 30 秒在 gpu.csv 留存显存和利用率。进程各自写 w0.log 至 w5.log；shards 中 .partial 为在跑片，完整片有 .jsonl 和 .meta。不得重复启动同一任务。全量不复用抽查输出，另用独立统计快照完成合并校验。
