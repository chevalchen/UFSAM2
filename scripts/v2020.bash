#!/usr/bin/env bash
set -euo pipefail
O=$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
date
test -z "$(git status --porcelain)"
"$P" -u scripts/v2020.py "$O" prepare
date
"$P" -u scripts/v2020.py "$O" train
sha256sum "$O"/*.json "$O"/*.pt "$O"/*.npz > "$O/outputs.sha256"
touch "$O/done"
date
