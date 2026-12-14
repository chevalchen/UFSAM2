"""Post-hoc leave-one-prompt-out replay from frozen EXP-016 V2 candidate scores."""
import json
import sys
from pathlib import Path

import numpy as np


def analyze(root):
    table=[]
    for i in range(500):
        with np.load(root/f'v{i}.npz') as d:
            table.append((d['stats'], d['gt'], d['parts']))
    z,g,parts=map(np.stack,zip(*table))
    s,tp,area=np.moveaxis(z,-1,0)
    q=tp/np.maximum(1,area+g[:,None,None,:,None,None]-tp)
    pool=root.parent/'pool2/pool-1.npz'
    with np.load(pool) as old:
        bad=old['hit'][:,5].all(1)&~(old['iou'][:,5,:,3]>=.5).all(1)
    assert bad.sum()==62
    summary={}
    for label,subset in [('parts',parts),('whole',~parts)]:
        rows={}
        for name,ids in [('Mix',[0,4,5,6]),('All',list(range(9)))]:
            r=s[subset][...,ids,:].reshape(250,3,3,2,-1)
            u=q[subset][...,ids,:].reshape(r.shape)
            result={}
            for drop in [-1,*ids]:
                keep=np.repeat(np.array(ids)!=drop,4)
                pick=r[...,keep].argmax(-1)
                v=u[...,keep]
                winner=np.take_along_axis(v,pick[...,None],axis=-1)[...,0]
                can=(v.max(-1)>=.5).all(-1)
                ok=(winner>=.5).all(-1)
                entry=dict(success=ok.sum(0).tolist(),oracle=can.sum(0).tolist(),
                           iou=(100*winner.mean((0,3))).round(4).tolist())
                if label=='parts':
                    entry.update(old62=[int(can[bad,0,2].sum()),int(ok[bad,0,2].sum())])
                if drop==-1:
                    entry.update(ids=ids,source_counts=[np.bincount(pick[:,i,2].ravel()//4,
                                         minlength=len(ids)).tolist() for i in range(3)])
                result[str(drop)]=entry
            rows[name]=result
        summary[label]=rows
    return summary


if __name__=='__main__':
    print(json.dumps(analyze(Path(sys.argv[1]))))
