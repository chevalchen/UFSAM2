set -eu
cd /data6/chensq/UFSAM2
R=$PWD/exp016_artifacts
O=$PWD/exp017_artifacts/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0
cd "$2"
test -z "$(git status --porcelain)"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
{ git rev-parse HEAD; date; nvidia-smi; sha256sum "$R"/{r1/M1-0.pt,cache1/data.sha256,cache1/inputs.json}; "$P" -m pip freeze; } > "$O/manifest"
test "$(sha256sum "$R/cache1/data.sha256" | cut -d' ' -f1)" = 80fb808fc82cea7c7344519aad9414028e09e3ebd45cd39dece2113409b31577
sha256sum -c "$R/r1/outputs.sha256" --quiet
"$P" -u scripts/extent017.py "$R" "$O"
sha256sum "$O"/*.pt > "$O/weights.sha256"
date
touch "$O/done"
