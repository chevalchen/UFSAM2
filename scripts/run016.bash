set -eu
cd /data6/chensq/UFSAM2
A=$PWD/exp014_artifacts
D=$PWD/exp016_artifacts/cache1
O=$PWD/exp016_artifacts/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export PYTHONPATH=$A/gf:$A/sam2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1
cd "$2"
test -z "$(git status --porcelain)"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
trap 'echo stopped $?; date' EXIT
{ git rev-parse HEAD; date; nvidia-smi; "$P" -m pip freeze; sha256sum "$D"/{inputs.json,manifest}; } > "$O/manifest"
mkdir "$O/smoke"
"$P" -u - "$D" "$O/smoke" <<'PY'
import sys
sys.path.insert(0,'scripts')
from train016 import *
d,o=map(Path,sys.argv[1:])
rows=[load(d,'val',i) for i in range(4)]
evaluate(rows,fit(rows,o,0,MODES),o,0)
print('smoke passed; discard all smoke weights')
PY
while ! test -e "$D/done"; do
    kill -0 "$(cat "$D/pid")" || exit 1
    sleep 5
done
sha256sum "$D/data.sha256" >> "$O/manifest"
date
"$P" -u scripts/train016.py "$D" "$O" 0 1 2
date
"$P" -u scripts/decode016.py "$O"
sha256sum "$O"/*.pt "$O"/dev-*.json "$O"/decode.jsonl > "$O/outputs.sha256"
touch "$O/done"
