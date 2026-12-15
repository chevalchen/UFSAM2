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

## SANSA Generalist · PartImageNet 外部对照

2026-12-15 12:37:28–13:31:23，2 号机双 RTX 3090，四片各 3,564 条。使用本地 in_context_generalist 的 adapter_generalist.pth、SAM2 Hiera-Large、stages [2,3]、channel_factor 0.8，原生掩码提示与 0.5 阈值。权重 SHA-256 见 [启动脚本](../scripts/sansa_pin.bash)，240 个 adapter 张量全部匹配。原生 SANSA 代码 d48ead5，评测脚本 a31927d。仓库根目录执行 `bash experiment_worktrees/exp018-sansa/scripts/sansa_pin.bash pin_gen1`，已有同名结果不可重复启动。

复用 EXP-007 的 seed 0、1-shot 清单及全部有效部件并集框裁剪，4,589 张查询图、40 类、14,256 个 episode。官方评价与逐类整数交并复算一致，四片及汇总哈希通过。[逐类结果](EXP-018-sansa-pin.json) 的 IoU 以百分数表示。

|模型|mIoU|FB-IoU|
|---|---:|---:|
|SANSA Generalist Large|41.53|65.71|
|GF-SAM|44.76|67.85|
|D3 M1 + MIX|52.65|75.35|

逐例比对类别、支持与查询 ID 全部一致。D3 平均领先 11.11 点，40 类中 33 类更高，逐类差的中位数为 +10.24 点。Generalist 在类 ID 25、26、27、30、31、32、38 上更高。骨干与监督不同，结果仅用于整套方法比较。
