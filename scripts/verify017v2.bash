set -eu
cd /data6/chensq/UFSAM2
D=$PWD/exp017_artifacts
R=$PWD/exp016_artifacts
O=$D/$1
C=$D/$3
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
cd "$2"
test -z "$(git status --porcelain)"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
{ git rev-parse HEAD; date; echo "$@"; nvidia-smi; head -1 "$C/manifest"; sha256sum "$R"/{cache1/data.sha256,r1/M1-0.pt} "$D"/t1/query.pt ../../exp015_artifacts/v2a/pair-{0,1,2}.pt; "$P" -m pip freeze; } > "$O/manifest"
"$P" -u scripts/test_verify017v2.py "$C"
echo smoke-ok
until test -e "$C/done"; do
    kill -0 "$(cat "$C/pid")" || exit 1
    sleep 10
done
sha256sum "$C"/{spin.json,outputs.sha256} >> "$O/manifest"
sha256sum -c "$C/outputs.sha256" --quiet
echo cache-verified
"$P" -u scripts/edit017v2.py "$C" "$O/edits.jsonl" > "$O/edit.log" 2>&1 &
edit=$!
echo "$edit" > "$O/jobs"
"$P" -u scripts/verify017v2.py "$C" "$O" > "$O/train.log" 2>&1 &
train=$!
echo "$train" >> "$O/jobs"
rc=0
wait "$train" || rc=1
wait "$edit" || rc=1
test "$rc" = 0
test "$(wc -l < "$O/edits.jsonl")" = 1139
sha256sum "$O"/*.pt "$O"/*.npz "$O/edits.jsonl" > "$O/outputs.sha256"
date
touch "$O/done"
