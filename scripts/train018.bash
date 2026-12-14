set -eu
cd /data6/chensq/UFSAM2
A=$PWD/exp014_artifacts
D=$PWD/exp018_artifacts
B=$D/a1
O=$D/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export PYTHONPATH=$A/gf:$A/sam2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$2"
test -z "$(git status --porcelain)"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
{ git rev-parse HEAD; date; echo "$@"; nvidia-smi; git -C "$A/gf" rev-parse HEAD; git -C "$A/sam2" rev-parse HEAD; sha256sum "$B/data.sha256" ../../exp016_artifacts/{cache1/data.sha256,r1/M1-0.pt}; "$P" -m pip freeze; } > "$O/manifest"
test -f "$B/done"
sha256sum -c "$B/data.sha256" --quiet
head -n 8 ../../exp015_artifacts/raw.manifest | tail -n 5 | sha256sum -c -
test "$(sha256sum ../../exp016_artifacts/cache1/data.sha256 | cut -d' ' -f1)" = 80fb808fc82cea7c7344519aad9414028e09e3ebd45cd39dece2113409b31577
for i in {0..5}; do
    CUDA_VISIBLE_DEVICES=$((i%2)) "$P" -u scripts/train018.py "$B" "$O" "$i" > "$O/$i.log" 2>&1 &
    echo $! >> "$O/jobs"
done
rc=0
while read -r pid; do wait "$pid" || rc=1; done < "$O/jobs"
test "$rc" = 0
test "$(find "$O" -name '*.pt' | wc -l)" = 36
sha256sum "$O"/*.pt > "$O/weights.sha256"
date
touch "$O/done"
