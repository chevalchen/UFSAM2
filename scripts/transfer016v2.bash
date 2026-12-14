set -eu
cd /data6/chensq/UFSAM2
A=$PWD/exp014_artifacts
D=$PWD/exp016_artifacts
O=$D/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export PYTHONPATH=$A/gf:$A/sam2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cd "$2"
test -z "$(git status --porcelain)"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
trap 'echo stopped $?; date' EXIT
{ git rev-parse HEAD; date; nvidia-smi; git -C "$A/gf" rev-parse HEAD; git -C "$A/sam2" rev-parse HEAD; sha256sum "$D"/{r1/outputs.sha256,pool2/outputs.sha256,cache1/data.sha256}; "$P" -m pip freeze; } > "$O/manifest"
head -n 8 ../../exp015_artifacts/raw.manifest | tail -n 5 | sha256sum -c -
sha256sum -c "$D/r1/outputs.sha256"
sha256sum -c "$D/pool2/outputs.sha256"
{ echo "$3"; sha256sum "$D"/v2a/results.json "$A"/c2/[pf]*:*.json* ../../exp007_artifacts/partimagenet_small_native_v3/episodes-1.jsonl /data6/chensq/datasets/partimagenet/annotations/test.json; } >> "$O/manifest"
worker(){
 gpu=$1
 shift
 CUDA_VISIBLE_DEVICES=$gpu "$P" -u scripts/external016v2.py "$D" "$O" "$@" > "$O/$gpu.log" 2>&1 &
 echo $! >> "$O/jobs"
}
worker 0 "$3" partimagenet:0 pascal_part:1 pascal_part:2 paco_part:3
worker 1 "$3" paco_part:0 pascal_part:0 pascal_part:3 paco_part:1 paco_part:2 fss:0
rc=0
while read -r pid; do wait "$pid" || rc=1; done < "$O/jobs"
test "$rc" = 0
sha256sum "$O"/*.jsonl > "$O/outputs.sha256"
touch "$O/done"
