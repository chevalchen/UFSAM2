"""Summarize paired validation evidence, preserving seed and stage."""
import json
import sys
from pathlib import Path
import numpy as np


def centers(cache,sib):
    import torch
    return np.stack([torch.load(cache/'data'/f'val-{i}.pt',map_location='cpu',
                                weights_only=True,mmap=True)[3].numpy().copy()
                     for i in np.flatnonzero(sib)])


def mistakes(a,truth):
    indices=a[:,:,4].astype(int)
    assert np.all((indices>=0)&(indices<1369))
    own,other,parent=[np.take_along_axis(t,indices[...,None],axis=-1)[...,0].astype(bool) for t in
                      (truth[:,:2],truth[:,1::-1],np.repeat(truth[:,2:],2,axis=1))]
    assert np.array_equal(own,a[:,:,1])
    return dict(other=int((~own&other).sum()),inside=int((~own&~other&parent).sum()),
                outside=int((~own&~other&~parent).sum()))


def report(root):
    def get(p):
        return json.loads(p.read_text())

    pairs=get(root.parent/'cache1/inputs.json')['pairs']['val']
    sib=np.array([p[2]!=-1 for p in pairs])
    assert sib.sum()==250 and len(pairs)==500
    truth=centers(root.parent/'cache1',sib)
    decoded=[]
    if (root/'decode.jsonl').exists():
        decoded=list(map(json.loads,(root/'decode.jsonl').read_text().splitlines()))
    summary={}
    for seed in range(3):
        path=root/f'dev-{seed}.json'
        if not path.exists(): continue
        rows=get(path)
        assert len(rows)==500
        pred={k:np.array([r[k] for r in rows]) for k in rows[0]}
        res={}
        for kind,mask in [('whole',~sib),('parts',sib)]:
            table={}
            targets={}
            for k,v in pred.items():
                a=v[mask]
                assert a.shape==(250,2,5) and np.isfinite(a).all()
                h=(a[:,:,1]>0).all(1)
                targets[k]=[h]
                vals=dict(ap=100*a[:,:,0].mean(),hit=100*a[:,:,1].mean(),
                          both=int(h.sum()),both5=int(a[:,:,2].prod(1).sum()),
                          same=int((a[:,0,4]==a[:,1,4]).sum()),
                          gap=100*(a[:,:,3] if kind=='parts' else a[:,0,3]).mean())
                if kind=='parts':
                    vals.update(mistakes(a,truth))
                if len(decoded)==500:
                    key=k+'-'+str(0 if k.startswith('P') else seed)
                    y=np.array([r[key] for r in decoded])[mask]
                    assert y.shape==(250,2) and ((y>=0)&(y<=1)).all()
                    ok=(y>=.5).all(1)
                    targets[k].append(ok)
                    vals.update(iou=100*y.mean(),left=100*y[:,0].mean(),right=100*y[:,1].mean(),
                                success=int(ok.sum()),hitFail=int((h&~ok).sum()),
                                successMiss=int((~h&ok).sum()))
                table[k]={n:round(float(x),4) for n,x in vals.items()}
            changes={}
            for k,j in [('P2','P1'),('P3','P1'),('M1','P1'),('M3','M1'),('M2','M1'),
                        ('M4','M3'),('M4','Aux'),('M5','M4'),('M5','M7'),('M6','M3'),('M5','M6')]:
                if k not in table or j not in table: continue
                changes[k+'-'+j]=[[int((a&~b).sum()),int((~a&b).sum())]
                                  for a,b in zip(targets[k],targets[j])]
            res[kind]=dict(metrics=table,changes=changes)
        summary[seed]=res
    return summary


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1]))))
