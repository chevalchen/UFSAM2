"""Validate frozen pools, summarize paired results, apply the registered gate."""
import json
import sys
from pathlib import Path
import numpy as np

MIX=list(range(16))
BOX=list(range(8))+list(range(16,20))+list(range(12,16))


def metrics(value,baseline,oracle=None):
    n=len(value)
    success=(value>=.5).all(-1)
    ref=(baseline>=.5).all(-1)
    record=dict(n=n,iou=(value.mean(0)*100).tolist(),mean=float(value.mean()*100),
                success=int(success.sum()),gain=int((success&~ref).sum()),
                loss=int((ref&~success).sum()),good=(value>=.5).sum(0).tolist())
    if oracle is not None:
        assert np.all(value<=oracle+1e-7)
        possible=(oracle>=.5).all(-1)
        record.update(possible=int(possible.sum()),gap=int(possible.sum()-success.sum()),
                      per_level=(oracle>=.5).sum(0).tolist())
    return record


def summarize(cache,out):
    pairs=json.loads((cache.parent.parent/'exp016_artifacts/cache1/inputs.json').read_text())['pairs']['val']
    parts=np.array([a!=-1 for _,_,a,_ in pairs])
    rows=json.loads((cache/'spin.json').read_text())['rows']
    disjoint=np.array([not any(f.startswith('test/') for f in r['files']) for r in rows])
    assert parts.sum()==250 and disjoint.sum()==401
    edits={'val':[], 'spin':[]}
    for line in (out/'edits.jsonl').read_text().splitlines():
        k,i,a=json.loads(line)
        assert i==len(edits[k])
        edits[k].append(a)
    results={}
    for seed in range(3):
        with np.load(out/f'pred-{seed}.npz') as data:
            for k in edits:
                iou=data[k+'_iou'].astype(float)
                picks=data[k+'_pick']
                assert np.isfinite(iou).all()
                methods={}
                for v,pick in enumerate(picks):
                    pool=BOX if v==5 else MIX
                    assert np.isin(pick,pool).all()
                    actual=np.take_along_axis(iou,pick[...,None],-1)[...,0]
                    methods[f'V{v}']=(actual,iou[:,:,pool].max(-1))
                ref=methods['V0'][0]
                old=np.array(edits[k])
                np.testing.assert_allclose(ref,old[...,0],atol=1e-6)
                methods['H3r']=(old[...,1],None)
                methods['H5-pair']=(old[...,2+seed],None)
                subsets={'siblings':parts,'parent':~parts} if k=='val' else {
                    'spin':slice(None),'disjoint':disjoint,'overlap':~disjoint}
                for group,idx in subsets.items():
                    block=results.setdefault(group,{})
                    for name,(value,oracle) in methods.items():
                        block.setdefault(name,[]).append(metrics(value[idx],ref[idx],None if oracle is None else oracle[idx]))
    a,b,c=[results[k] for k in ('siblings','parent','spin')]
    for block,success,possible in ((a,41,67),(b,84,120),(c,95,179)):
        for row in block['V0']:
            assert (row['success'],row['possible'])==(success,possible)
    gate={}
    for v in ('V4','V5'):
        def avg(block,field='success',key=v):
            return np.mean([row[field] for row in block[key]],axis=0)
        gate[v]={k:bool(x) for k,x in dict(
            siblings=all(row['success']>41 for row in a[v]),
            gap=avg(a,'gap')<26, parent=avg(b)>=84,
            whole_iou=avg(b,'iou')[0]>=avg(b,'iou','V0')[0],
            part_iou=avg(b,'iou')[1]>=avg(b,'iou','V0')[1],
            subpart=avg(c,'iou')[2]>avg(c,'iou','V0')[2],
            triple=avg(c)>95).items()}
    passed=[v for v in gate if all(gate[v].values())]
    chosen=max(passed,key=lambda v:sum(t['success'] for t in a[v]),default=None)
    return dict(gate=gate,chosen=chosen,results=results)


if __name__=='__main__':
    print(json.dumps(summarize(*map(Path,sys.argv[1:3])),allow_nan=False))
