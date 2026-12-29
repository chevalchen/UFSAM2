#!/usr/bin/env bash
set -euo pipefail
root=/data6/chensq/UFSAM2
deps=$root/exp020_artifacts/deps
stage=$1
out=$root/exp020_artifacts/$2
prior=$root/exp020_artifacts/${3:-none}
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
test -z "$(git status --porcelain)"
mkdir "$out"
exec > "$out/log" 2>&1
echo $$ > "$out/pid"
A=$root/exp014_artifacts
D=$root/exp018_artifacts
if [[ $stage == native ]]; then
    export PYTHONPATH=$A/gf:$A/sam2
else
    test "$stage" = scan
    export PYTHONPATH=$deps/ucode/sam2:$A/gf
    echo "d1f5b587b979918f0dd5e7e6623b3165997efc9b48bb22bdb9f3700c6b348e62  $deps/u.pt" |sha256sum -c -
    echo "f4f496c8d41be8d4512c01bcc575bf974231dfc2ed0592ab7b1278f5dbbcda9d  $deps/code.tar.gz" |sha256sum -c -
    "$P" - "$deps" <<'PY'
import sys,tarfile
from pathlib import Path
d=Path(sys.argv[1])
with tarfile.open(d/'code.tar.gz') as tar:
    for item in tar:
        if item.isfile():
            assert tar.extractfile(item).read()==(d/'ucode'/item.name).read_bytes(),item.name
PY
fi
{ date; git rev-parse HEAD; echo "$@"; nvidia-smi -i 0; git -C "$A/gf" rev-parse HEAD; git -C "$A/sam2" rev-parse HEAD; sha256sum "$D/a1/data.sha256" "$D/t1/D3-0.pt" "$deps/u.pt" "$deps/code.tar.gz"; "$P" -m pip freeze; } > "$out/manifest"
sha256sum -c "$D/a1/data.sha256" --quiet
sha256sum -c "$D/t1/weights.sha256" --quiet
nvidia-smi -i 0 --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$out/gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true; date' EXIT
mkdir "$out/smoke" "$out/data"
date
"$P" -u scripts/${stage}020.py "$out/smoke" 0 1 smoke "$prior/smoke" > "$out/smoke.log" 2>&1
echo smoke-ok
date
if [[ $stage == scan ]]; then
    "$P" scripts/report020.py "$out" "$prior" smoke
    touch "$out/ready"
    while ! test -f "$prior/done";do
        kill -0 "$(cat "$prior/pid")" || exit 1
        sleep 30
    done
    sha256sum -c "$prior/data.sha256" --quiet
    echo prior-verified
    date
fi
for w in 0 1 2 3;do
    "$P" -u scripts/${stage}020.py "$out/data" "$w" 4 formal "$prior/data" > "$out/$w.log" 2>&1 &
    echo $! >> "$out/jobs"
    sleep 1
done
rc=0
while read -r p;do wait "$p" || rc=1;done < "$out/jobs"
test "$rc" == 0
test "$(find "$out/data" -name '*.npz'|wc -l)" == 3900
sha256sum "$out"/data/*.npz > "$out/data.sha256"
if [[ $stage == scan ]]; then
    "$P" -u scripts/report020.py "$out" "$prior"
    sha256sum "$out/summary.json" > "$out/report.sha256"
fi
touch "$out/done"
echo complete
