set -eu
cd /data6/chensq/UFSAM2
D=$PWD/exp016_artifacts/cache1
A=$PWD/exp014_artifacts
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export PYTHONPATH=$A/gf:$A/sam2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0
cd experiment_worktrees/exp016-cache
test -z "$(git status --porcelain)"
mkdir "$D"
echo $$ > "$D/pid"
exec > "$D/log" 2>&1
{ git rev-parse HEAD; git -C "$A/gf" rev-parse HEAD; git -C "$A/sam2" rev-parse HEAD; date; nvidia-smi; "$P" -m pip freeze; } > "$D/manifest"
head -n 8 ../../exp015_artifacts/raw.manifest | tail -n 5 | sha256sum -c -
test "$(sha256sum ../../exp015_artifacts/raw.sha256 | cut -d' ' -f1)" = 9e38d1c34c5b49247d8ff0851a931b7d189e5d4970c0559fb9be33f7f967f3e3
"$P" -u scripts/cache016.py "$D"
cd "$D"
sha256sum inputs.json data/*.pt > data.sha256
date
touch done
