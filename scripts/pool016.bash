set -eu
cd /data6/chensq/UFSAM2
A=$PWD/exp014_artifacts
D=$PWD/exp016_artifacts
O=$D/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export PYTHONPATH=$A/gf:$A/sam2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1
cd "$2"
test -z "$(git status --porcelain)"
test -e "$D/r1/done"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
trap 'echo stopped $?; date' EXIT
{ git rev-parse HEAD; date; nvidia-smi; sha256sum "$D"/{r1/outputs.sha256,cache1/data.sha256,r1/manifest}; } > "$O/manifest"
sha256sum -c "$D/r1/outputs.sha256"
"$P" -u scripts/pool016.py "$D" "$O"
sha256sum "$O"/*.npz "$O/summary.json" > "$O/outputs.sha256"
touch "$O/done"
