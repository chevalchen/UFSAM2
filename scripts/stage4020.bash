set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
O=$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
R=/data6/chensq/UFSAM2
E=$R/exp020_artifacts
A=$R/exp014_artifacts
test -z "$(git status --porcelain)"
mkdir "$O/smoke"
date
nvidia-smi -i 1 --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$O/gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true;date' EXIT
for f in "$E/t1/report.sha256" "$E/v2b/outputs.sha256" "$R/exp019_artifacts/v2r1/outputs.sha256" "$R/exp018_artifacts/t1/weights.sha256";do (cd "$(dirname "$f")"; sha256sum -c "$f" --quiet);done
echo "d1f5b587b979918f0dd5e7e6623b3165997efc9b48bb22bdb9f3700c6b348e62  $E/deps/u.pt"|sha256sum -c -
(cd "$E/full3"; test -f done; sha256sum -c outputs.sha256 --quiet)
sha256sum "$E/v2b/D3.npz" "$E/full3/outputs.sha256" "$E/t1/models.pt" > "$O/inputs.sha256"
export PYTHONPATH=$A/gf:$A/sam2
"$P" -u scripts/stage4020.py "$O" fit
for mode in smoke formal;do
 for stage in native scan;do
    export PYTHONPATH=$A/gf:$A/sam2
    if [[ $stage == scan ]];then export PYTHONPATH=$E/deps/ucode/sam2:$A/gf;fi
    dir=$O
    n=5
    if [[ $stage == scan ]];then n=7;fi
    if (( $(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits) < 20000 ));then n=3;fi
    if [[ $mode == smoke ]];then dir=$O/smoke;n=1;fi
    date;echo "$stage $mode"
    pids=()
    for ((j=0;j<n;j++));do
        "$P" -u scripts/stage4020.py "$dir" "$stage" "$mode" > "$dir/$stage-$j.log" 2>&1 &
        pids+=($!)
        echo $! >> "$dir/jobs"
        sleep 2
    done
    rc=0
    for pid in "${pids[@]}";do wait "$pid" || rc=1;done
    test "$rc" == 0
    touch "$dir/$stage.done"
 done
done
"$P" scripts/stage4020.py "$O" report
sha256sum "$O"/support.pt "$O"/limit.json "$O"/*.npy "$O"/*.npz "$O"/*.jsonl "$O/summary.json" > "$O/outputs.sha256"
touch "$O/done"
