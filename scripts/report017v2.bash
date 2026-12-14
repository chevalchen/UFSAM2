set -eu
cd /data6/chensq/UFSAM2
D=$PWD/exp017_artifacts
O=$D/$1
C=$D/$3
V=$D/$4
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
cd "$2"
test -z "$(git status --porcelain)"
mkdir "$O"
echo $$ > "$O/pid"
exec > "$O/log" 2>&1
{ git rev-parse HEAD; date; echo "$@"; head -1 "$C/manifest"; head -1 "$V/manifest"; } > "$O/manifest"
until test -e "$V/done"; do
    kill -0 "$(cat "$V/pid")" || exit 1
    sleep 10
done
sha256sum "$V/outputs.sha256" "$C/outputs.sha256" >> "$O/manifest"
sha256sum -c "$V/outputs.sha256" --quiet
"$P" scripts/report017v2.py "$C" "$V" > "$O/summary.json"
sha256sum "$O/summary.json"
date
touch "$O/done"
