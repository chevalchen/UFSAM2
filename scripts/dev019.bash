set -eu
cd /data6/chensq/UFSAM2
A=$PWD/exp014_artifacts
D=$PWD/exp018_artifacts
O=$PWD/exp019_artifacts/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export PYTHONPATH=$A/gf:$A/sam2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$2"
test -z "$(git status --porcelain)"
mkdir -p "$(dirname "$O")"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
{ git rev-parse HEAD; date; echo "$@"; nvidia-smi; git -C "$A/gf" rev-parse HEAD; git -C "$A/sam2" rev-parse HEAD; sha256sum "$D"/{a1/data.sha256,t1/weights.sha256,full1/outputs.sha256,extra1/outputs.sha256} ../../exp016_artifacts/cache1/data.sha256; "$P" -m pip freeze; } > "$O/manifest"
sha256sum -c "$D/a1/data.sha256" --quiet
sha256sum -c "$D/t1/weights.sha256" --quiet
head -n 8 ../../exp015_artifacts/raw.manifest | tail -n 5 | sha256sum -c -
test "$(sha256sum ../../exp016_artifacts/cache1/data.sha256 | cut -d' ' -f1)" = 80fb808fc82cea7c7344519aad9414028e09e3ebd45cd39dece2113409b31577
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$O/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; date' EXIT
T=$O/../t1
for i in {0..5}; do grep -q '^{' "$T/$i.log"; done
test "$(find "$T" -name 'D0-*.pt' | wc -l)" = 19
sha256sum "$T"/D0-*.pt >> "$O/manifest"
"$P" -u scripts/dev019.py "$O" init
for k in B C; do
    for i in {0..7}; do
        CUDA_VISIBLE_DEVICES=$((i%2)) "$P" -u scripts/dev019.py "$O" "$k" "$i" > "$O/$k-$i.log" 2>&1 &
        echo $! >> "$O/$k.jobs"
        sleep 1
    done
    rc=0
    while read -r pid; do wait "$pid" || rc=1; done < "$O/$k.jobs"
    test "$rc" = 0
    "$P" -u scripts/dev019.py "$O" "$k" finish
done
sha256sum "$O"/*.jsonl "$O"/*.json "$O"/*.pt > "$O/outputs.sha256"
touch "$O/done"
