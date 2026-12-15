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
H=$PWD/../../exp016_artifacts/full1/final
test -f "$H/verified"
test -f "$D/t1/done"
test -f "$D/v1/done"
sha256sum "$D"/{t1/weights.sha256,v1/summary.json} "$H"/{summary.json,outputs.sha256} "$A"/c2/fss:0.json* ../../exp007_artifacts/partimagenet_small_native_v3/episodes-1.jsonl >> "$O/manifest"
echo "0464c8da66f4437babc447c04123835ae389a73b939bd5b1a426782b12428f74  $D/t1/weights.sha256
018cbd993549573eda73b96ee31bd4f15c0a1b3efa168fde33df621c7a7efd43  $D/v1/summary.json
cf45a4e0325492d697f7b2800d57fa5b0e64f5aedf9be4f0bb9f571b74b6309b  $H/summary.json
de2acf8856275f845796f020f98ba0cb3316e21d5225b40ffac147234e5707ac  $H/outputs.sha256" | sha256sum -c -
sha256sum -c "$D/t1/weights.sha256" --quiet
sha256sum -c "$H/outputs.sha256" --quiet
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$O/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; date' EXIT
for i in {0..7}; do
    CUDA_VISIBLE_DEVICES=$((i%2)) "$P" -u scripts/extra018.py "$O" "$i" > "$O/$i.log" 2>&1 &
    echo $! >> "$O/jobs"
    sleep 1
done
rc=0
while read -r pid; do wait "$pid" || rc=1; done < "$O/jobs"
test "$rc" = 0
"$P" -u scripts/extra018.py "$O" finish
sha256sum "$O"/*.jsonl "$O"/*.meta "$O/summary.json" > "$O/outputs.sha256"
sha256sum -c "$O/outputs.sha256" --quiet
touch "$O/done"
