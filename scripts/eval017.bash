set -eu
cd /data6/chensq/UFSAM2
A=$PWD/exp014_artifacts
D=$PWD/exp017_artifacts
O=$D/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export PYTHONPATH=$A/gf:$A/sam2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cd "$2"
test -z "$(git status --porcelain)"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
while ! test -f "$D/t1/done"; do kill -0 "$(cat "$D/t1/pid")" || exit 1; sleep 5; done
{ git rev-parse HEAD; date; nvidia-smi; git -C "$A/gf" rev-parse HEAD; git -C "$A/sam2" rev-parse HEAD; sha256sum "$D"/{spin-official.zip,t1/weights.sha256} ../../exp016_artifacts/{v2a/outputs.sha256,r1/M1-0.pt}; "$P" -m pip freeze; } > "$O/manifest"
test "$(sha256sum "$D/spin-official.zip" | cut -d' ' -f1)" = e5a658f572a3095533b0deabbe605cea78acb5133f426a64554dfb536611590d
sha256sum -c "$D/t1/weights.sha256"
head -n 8 ../../exp015_artifacts/raw.manifest | tail -n 5 | sha256sum -c -
sha256sum -c ../../exp016_artifacts/v2a/outputs.sha256 --quiet
for m in "$@"; do
    case "$m" in
        paco) gpu=0 ;;
        spin) gpu=1 ;;
        *) continue ;;
    esac
    CUDA_VISIBLE_DEVICES=$gpu "$P" -u scripts/scope017.py "$O" "$m" > "$O/$m.log" 2>&1 &
    echo $! >> "$O/jobs"
done
rc=0
while read -r pid; do wait "$pid" || rc=1; done < "$O/jobs"
test "$rc" = 0
sha256sum "$O"/*.npz > "$O/outputs.sha256"
date
touch "$O/done"
