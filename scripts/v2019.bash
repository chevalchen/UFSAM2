set -eu
cd /data6/chensq/UFSAM2
A=$PWD/exp014_artifacts
D=$PWD/exp018_artifacts
O=$PWD/exp019_artifacts/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$A/gf:$A/sam2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$2"
test -z "$(git status --porcelain)"
mkdir -p "$(dirname "$O")"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
{ git rev-parse HEAD; date; echo "$@"; nvidia-smi -i 0; git -C "$A/gf" rev-parse HEAD; git -C "$A/sam2" rev-parse HEAD; sha256sum "$D"/{a1/data.sha256,t1/weights.sha256,full1/outputs.sha256,extra1/outputs.sha256} ../../exp016_artifacts/cache1/data.sha256; "$P" -m pip freeze; } > "$O/manifest"
sha256sum -c "$D/a1/data.sha256" --quiet
sha256sum -c "$D/t1/weights.sha256" --quiet
head -n 8 ../../exp015_artifacts/raw.manifest | tail -n 5 | sha256sum -c -
test "$(sha256sum ../../exp016_artifacts/cache1/data.sha256 | cut -d' ' -f1)" = 80fb808fc82cea7c7344519aad9414028e09e3ebd45cd39dece2113409b31577
nvidia-smi -i 0 --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$O/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; date' EXIT
T=$O/../t1
H=$O/../full1
test -f "$T/done" && test -f "$H/done" || exit 1
echo "042d64021b5e16fa4835f01369b6b4f7cbf7d7005247399e3a409b6753b42cec  $H/outputs.sha256
050d4f5d98c36ff0d958ec394735a215318c10d5b703691fef7107cf29f407f9  $T/weights.sha256" | sha256sum -c -
for hash in "$T/weights.sha256" "$H/outputs.sha256" "$D/full1/outputs.sha256" "$D/extra1/outputs.sha256"; do
    sha256sum -c "$hash" --quiet
    sha256sum "$hash" >> "$O/manifest"
done
sha256sum "$D/a1/D3.json" "$D/t1/D3-0.pt" >> "$O/manifest"
date
"$P" -u scripts/v2019.py "$O" train > "$O/train.log" 2>&1
sha256sum "$O"/*.pt > "$O/weights.sha256"
touch "$O/trained"
for mode in smoke formal; do
    for i in {0..3}; do
        "$P" -u scripts/v2019.py "$O" "$mode" "$i" > "$O/$mode-$i.log" 2>&1 &
        echo $! >> "$O/$mode.jobs"
        sleep 1
    done
    rc=0
    while read -r pid; do wait "$pid" || rc=1; done < "$O/$mode.jobs"
    test "$rc" = 0
    echo "$mode ok"
    date
done
"$P" -u scripts/v2019.py "$O" finish
sha256sum "$O"/*.jsonl "$O"/*.meta "$O/summary.json" > "$O/outputs.sha256"
sha256sum -c "$O/outputs.sha256" --quiet
touch "$O/evaluated"
"$P" -u scripts/speed019.py "$O" v2 > "$O/speed.log" 2>&1
sha256sum "$O/timing.json" > "$O/timing.sha256"
touch "$O/done"
