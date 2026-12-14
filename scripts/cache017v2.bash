set -eu
cd /data6/chensq/UFSAM2
A=$PWD/exp014_artifacts
D=$PWD/exp017_artifacts
R=$PWD/exp016_artifacts
O=$D/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export PYTHONPATH=$A/gf:$A/sam2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$2"
test -z "$(git status --porcelain)"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
{ git rev-parse HEAD; date; echo "$@"; nvidia-smi; git -C "$A/gf" rev-parse HEAD; git -C "$A/sam2" rev-parse HEAD; sha256sum "$D"/{spin-official.zip,t1/weights.sha256,d1/outputs.sha256,d1/spin.json} "$R"/{cache1/data.sha256,r1/M1-0.pt}; "$P" -m pip freeze; } > "$O/manifest"
test "$(sha256sum "$R/cache1/data.sha256" | cut -d' ' -f1)" = 80fb808fc82cea7c7344519aad9414028e09e3ebd45cd39dece2113409b31577
test "$(sha256sum "$D/d1/outputs.sha256" | cut -d' ' -f1)" = bc7a632592e02c37b436bf684243c84d45781e5296e59440edaa6bc458542c69
sha256sum -c "$D/t1/weights.sha256"
head -n 8 ../../exp015_artifacts/raw.manifest | tail -n 5 | sha256sum -c -
sha256sum -c "$D/d1/outputs.sha256" --quiet
sha256sum -c "$R/r1/outputs.sha256" --quiet
(cd "$R/cache1"; sha256sum -c data.sha256 --quiet) &
verify=$!
for i in {0..5}; do
    gpu=0
    if ((i>=4)); then gpu=1; fi
    CUDA_VISIBLE_DEVICES=$gpu "$P" -u scripts/cache017v2.py "$O" "$i" 6 > "$O/$i.log" 2>&1 &
    echo $! >> "$O/jobs"
done
rc=0
wait "$verify" || rc=1
while read -r pid; do wait "$pid" || rc=1; done < "$O/jobs"
test "$rc" = 0
cmp "$O/spin.json" "$D/d1/spin.json"
test "$(find "$O" -name '*.npz' | wc -l)" = 2339
sha256sum "$O"/*.npz > "$O/outputs.sha256"
date
touch "$O/done"
