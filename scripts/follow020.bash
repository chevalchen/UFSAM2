#!/usr/bin/env bash
set -euo pipefail
E=/data6/chensq/UFSAM2/exp020_artifacts
O=$E/$1
P=/data6/chensq/miniconda3/envs/sam2coco/bin/python
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test -z "$(git status --porcelain)"
export PYTHONPATH=$E/deps/ucode/sam2:$E/../exp014_artifacts/gf
"$P" scripts/learn020.py "$O" "$E" smoke
touch "$O/ready"
while ! test -f "$E/s1/done";do
    kill -0 "$(cat "$E/s1/pid")" || exit 1
    sleep 30
done
sha256sum -c "$E/s1/report.sha256" --quiet
sha256sum -c "$E/s1/data.sha256" --quiet
sha256sum -c "$E/n2/data.sha256" --quiet
PYTHONPATH=scripts:$PYTHONPATH "$P" - "$O" "$E" <<'PY'
from pathlib import Path
import sys,json
from report020 import load,report,mismatches
from point020 import report as one
o,e=map(Path,sys.argv[1:])
s=json.loads((e/'s1/summary.json').read_text())
c=s['C']['-1']['part']['controls']
h=s['H']['-1']['part']['controls']
b=s['B']['-1']
def gain(x):
    return x['reliable']['macro']-max(x[k]['macro'] for k in ('fixed','area','wrong'))
ceiling=c['O_ten']['macro']>c['O_native']['macro'] and b['swap']['controls']['O_ten']['rescued']>0
positive=ceiling and gain(c)>0 and gain(h)>0 and b['whole']['controls']['reliable']['mean']>=b['whole']['controls']['G7']['mean'] and b['whole_part']['controls']['reliable']['success']>=b['whole_part']['controls']['G7']['success']
focus='transfer' if positive else ('calibration' if ceiling else 'native_fallback')
r=dict(focus=focus,C=gain(c),H=gain(h),ceiling=ceiling,positive=positive)
if (e/'u1/A.done').exists():
    r['one']=one(e/'u1','A',500,e/'n2/data',e/'s1/data')
for k in 'AC':
    d=load(e/'s1/data',e/'n2/data',k)
    keep=(d['truth']>0)
    if k=='A':keep=keep.reshape(-1,2).all(1).repeat(2)
    d={a:v[keep] for a,v in d.items()}
    r['nonempty_'+k]=report(d,0,mismatches(d))
(o/'decision.json').write_text(json.dumps(r,indent=2,allow_nan=False))
print('diagnosis',focus,gain(c),gain(h))
PY
date
nvidia-smi -i 0 --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "$O/gpu.csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true; date' EXIT
for stage in native scan;do
    mkdir "$O/$stage"
    if [[ $stage = native ]];then
        export PYTHONPATH=$E/../exp014_artifacts/gf:$E/../exp014_artifacts/sam2
        cmd="import native020 as a; a.run(a.Path(a.sys.argv[1]),int(a.sys.argv[2]),4,False,['D3'])"
    else
        export PYTHONPATH=$E/deps/ucode/sam2:$E/../exp014_artifacts/gf
        cmd="import scan020 as a; a.run(a.Path(a.sys.argv[1]),int(a.sys.argv[2]),4,False,a.Path(a.sys.argv[3]),['D3'])"
    fi
    for w in 0 1 2 3;do
        "$P" -u -c "import sys,torch,cv2;sys.path.insert(0,'scripts');torch.set_num_threads(1);cv2.setNumThreads(1);$cmd" "$O/$stage" "$w" "$O/native" > "$O/$stage-$w.log" 2>&1 &
        echo $! >> "$O/$stage.jobs"
        sleep 1
    done
    rc=0
    while read -r p;do wait "$p" || rc=1;done < "$O/$stage.jobs"
    test "$rc" == 0
    test "$(find "$O/$stage" -name '*.npz'|wc -l)" == 2394
    sha256sum "$O/$stage"/*.npz > "$O/$stage.sha256"
    echo "$stage complete"
    date
done
"$P" -u scripts/learn020.py "$O" "$E"
sha256sum "$O"/*.json "$O"/*.npz "$O/models.pt" > "$O/report.sha256"
touch "$O/done"
