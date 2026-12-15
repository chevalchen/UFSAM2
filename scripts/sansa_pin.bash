set -eu
cd /data6/chensq/UFSAM2
O=$PWD/exp018_artifacts/$1
S=$PWD/experiment_worktrees/exp018-sansa/scripts/sansa_pin.py
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
mkdir "$O"
exec > "$O/log" 2>&1
date
cd experiment_worktrees/exp007-part-v3/UFSAM2
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
test "$(git rev-parse HEAD)" = d48ead594fedd45c75eee058aa06a15471a14fbc
test -z "$(git status --porcelain)"
git -C "$(dirname "$S")" rev-parse HEAD
echo "7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b  $O/../sansa_pin_weights/sam2_hiera_large.pt
e0c98a4da2888da3350bc7f1690317ae288349f1c4f1392ed3bdb2f01e5e2cfd  $O/../sansa_pin_weights/adapter_generalist.pth" | sha256sum -c -
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((i%2)) "$P" -u "$S" "$O" "$i" > "$O/$i.log" 2>&1 &
    echo $! >> "$O/jobs"
    sleep 1
done
rc=0
while read -r pid; do wait "$pid" || rc=1; done < "$O/jobs"
test "$rc" = 0
CUDA_VISIBLE_DEVICES=0 "$P" -u "$S" "$O" finish
sha256sum "$O"/*.jsonl "$O/summary.json" > "$O/outputs.sha256"
date
touch "$O/done"
