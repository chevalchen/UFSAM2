"""Paired coverage, selection and retention; all query-label uses are offline."""
import json
import sys
from pathlib import Path
import numpy as np
from exp016v2 import HEADS, POOLS


def read(root):
    assert (root/'done').exists()
    for j in (0,1):
        assert [int(v) for v in (root/f'{j}.jsonl').read_text().splitlines()]==list(range(j,500,2))
    results=[]
    for i in range(500):
        with np.load(root/f'v{i}.npz') as d:
            results.append(tuple(d[k] for k in ('stats','gt','hit','parts')))
    return list(map(np.stack,zip(*results)))


def compute(root):
    z,gt,hit,parts=read(root)
    assert parts.sum()==250 and np.isfinite(z).all()
    rank,tp,area=np.moveaxis(z,-1,0)
    y=gt[:,None,None,:,None,None]
    assert (tp<=y).all() and (tp<=area).all()
    iou=tp/np.maximum(area+y-tp,1)
    order={k:[4*g+j for g in groups for j in ([0] if k=='B1' else range(4))]
           for k,groups in POOLS.items()}
    def flat(x):return x.reshape(*x.shape[:-2],-1)
    def pick(x,idx):return np.take_along_axis(x,idx[...,None],-1)[...,0]
    selected={}
    attainable={}
    for k,ids in order.items():
        v=flat(iou)[...,ids]
        selected[k]=pick(v,flat(rank)[...,ids].argmax(-1))
        attainable[k]=v.max(-1)
    pred=selected['B0']
    best=attainable['B0']
    ok=(pred>=.5).all(-1)
    possible=(best>=.5).all(-1)
    both=hit.astype(bool).all(-1)
    fail=both&~possible
    report={}
    for kind,idx in [('parts',parts),('whole',~parts)]:
        old=np.load(root.parent/'pool2'/f'pool-{int(kind=="parts")}.npz')
        data={}
        for j,head in enumerate(HEADS):
            j0=[1,4,5][j]
            ref=old['iou'][:,j0]
            refok=(ref[:,:,2]>=.5).all(-1)
            refcan=(ref[:,:,3]>=.5).all(-1)
            reffail=old['hit'][:,j0].all(-1)&~refcan
            assert np.array_equal(both[idx,0,j],old['hit'][:,j0].all(-1))
            drift=[int((a!=v).sum()) for a,v in [(ok[idx,0,j],refok),(possible[idx,0,j],refcan)]]
            rows={}
            for k in order:
                sub=selected[k][idx,:,j]
                yes=(sub>=.5).all(-1)
                can=(attainable[k][idx,:,j]>=.5).all(-1)
                assert not (yes&~can).any()
                missed=fail[idx,:,j]
                orig=ok[idx,:,j]
                def count(v):return v.sum(0).astype(int).tolist()
                rows[k]=dict(success=count(yes),oracle=count(can),hitfail=count(missed),
                             recover=count(missed&yes),cover=count(missed&can),
                             added=count(~orig&yes),lost=count(orig&~yes),
                             iou=(100*sub.mean((0,2))).round(4).tolist(),
                             left=(100*sub[:,:,0].mean(0)).round(4).tolist(),
                             right=(100*sub[:,:,1].mean(0)).round(4).tolist(),
                             old0=[int((reffail&can[:,0]).sum()),int((reffail&yes[:,0]).sum()),
                                   int((refok&yes[:,0]).sum())])
            data[head]=dict(drift=drift,old_fail=int(reffail.sum()),rows=rows)
        report[kind]=data
    # At failure, separate excess area from incomplete support in each failed endpoint.
    g=parts&fail[:,0,2]
    assert report['parts']['M7']['old_fail']==62
    bad=best[:,0,2]<.5
    idx=flat(iou[:,0,2,:,:1]).argmax(-1)
    a=pick(flat(area[:,0,2,:,:1]),idx)
    typ=np.where(a>gt,'over','under')
    diag={}
    for name,mask in [('over',a>gt),('under',a<=gt)]:
        t=mask&bad&g[:,None]
        diag[name]=dict(n=int(t.sum()),median_gt_pct=round(float(np.median(gt[t])*100/518**2),3) if t.any() else None,
                        fixed={k:int(((v[:,0,2]>=.5)&t).sum()) for k,v in attainable.items()})
    report['endpoint']=diag
    return report


if __name__=='__main__':
    print(json.dumps(compute(Path(sys.argv[1]))))
