# EXP-018 补测｜seed 0

按用户要求，后续暂时固定初始化 0，覆盖 EXP-019 原方案中的三种子安排。先复用 t1 的 D1、D2、D3 M1 权重，冻结 DINOv2-L 和 SAM2-Small，沿用 MIX、Soft Dice 和完整 1-shot。PartImageNet 14,256 条分为七片，FSS-1000 2,400 条一片，两卡各四进程。每条同时复跑 D0 对账历史 M1Mix，GF 沿用历史。逐类累计交并后宏平均，报告 mIoU 与 FB-IoU，按同种子与另外两套部件集对齐。单种子不估计训练波动。

启动命令为 `bash experiment_worktrees/exp018-extra/scripts/extra018.bash extra1 experiment_worktrees/exp018-extra`，产物在 exp018_artifacts/extra1。

## COMPLETE · 2026-12-15

2 号机双 RTX 3090，快照 b42cfe4，11:41:01 至 12:24:55。八片 16,656 个 episode，D0 逐例交并与历史 M1Mix 相同，输出校验通过。[补测汇总含 FB-IoU](EXP-018-extra-summary.json)，服务器 summary.json SHA-256 为 1c09ff90d8f5728ace7b4d39e1fb01de289b4de34a33a57b4f1a75d43ff232fd。

前两列复用 [第二阶段](EXP-018-stage2.md) seed 0。单位均为 1-shot mIoU 百分点。

|版本|PASCAL-Part|PACO-Part|PartImageNet|FSS-1000|
|---|---:|---:|---:|---:|
|GF-SAM|46.49|38.05|44.76|86.32|
|D0|52.05|42.37|51.94|86.84|
|D1|52.48|42.47|51.51|87.28|
|D2|52.47|42.38|51.87|86.83|
|D3|52.96|43.17|52.65|87.05|

D3 相对 D0 分别提高 0.90、0.80、0.71、0.21 点，三个部件集均居首。D1 的 FSS 最高，PartImageNet 下降 0.43 点。建议 D3 作为性能候选，D0 保留历史归因对照。PASCAL 上 D3 相对 D2 在另外两个初始化均未领先，不能将这轮优势外推到所有初始化。
