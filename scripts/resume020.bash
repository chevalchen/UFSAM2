set -euo pipefail
O=$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
src=$O/../v2a
cd "$O"
script=$OLDPWD/scripts
date
cp "$src"/{A,B,C,H,D3}.npz "$src/weights.pt" .
sha256sum *.npz weights.pt > inputs.sha256
(cd "$src";sha256sum -c "$O/inputs.sha256")
"$P" -u "$script/v2020.py" "$O" resume
"$P" "$script/check020.py" > diagnostic.txt
tail -1 diagnostic.txt > diagnostic.json
sha256sum *.json *.npz weights.pt > outputs.sha256
touch done
date
