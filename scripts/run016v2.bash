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
for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$i "$P" -u scripts/exp016v2.py "$D" "$O" "$i" > "$O/$i.log" 2>&1 &
    echo $! >> "$O/jobs"
done
rc=0
while read -r pid; do wait "$pid" || rc=1; done < "$O/jobs"
test "$rc" = 0
sha256sum "$O"/v*.npz > "$O/outputs.sha256"
touch "$O/done"
