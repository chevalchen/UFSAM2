set -eu
cd /data6/chensq/UFSAM2
O=$PWD/exp018_artifacts/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
cd "$2"
test -z "$(git status --porcelain)"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
{ git rev-parse HEAD; date; echo "$@"; "$P" -V; sha256sum ../../exp012_artifacts/raw/verified.zip ../../exp016_artifacts/cache1/inputs.json ../../exp014_artifacts/c2/paco_part:*.jsonl; } > "$O/manifest"
"$P" -u scripts/sample018.py "$O"
sha256sum "$O"/*.json > "$O/data.sha256"
date
touch "$O/done"
