# EXP-018 补测｜seed 0

按用户要求，后续暂时固定初始化 0，覆盖 EXP-019 原方案中的三种子安排。先复用 t1 的 D1、D2、D3 M1 权重，冻结 DINOv2-L 和 SAM2-Small，沿用 MIX、Soft Dice 和完整 1-shot。PartImageNet 14,256 条分为七片，FSS-1000 2,400 条一片，两卡各四进程。每条同时复跑 D0 对账历史 M1Mix，GF 沿用历史。逐类累计交并后宏平均，报告 mIoU 与 FB-IoU，按同种子与另外两套部件集对齐。单种子不估计训练波动。

启动命令为 `bash experiment_worktrees/exp018-extra/scripts/extra018.bash extra1 experiment_worktrees/exp018-extra`，产物在 exp018_artifacts/extra1。
