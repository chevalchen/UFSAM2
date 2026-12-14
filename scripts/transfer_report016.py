"""Verified pilot means by episode; full benchmark uses class means per fold."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def report(folder,full):
    folder=folder.resolve()
    assert (folder/'done').exists()
    modes=['GF','M1B0','M1B4','M1Mix','M7B0','M7B4','M7Mix']
    splits={'pascal_part':[2500,959,2500,2500],'paco_part':[2500]*4,
            'partimagenet':[14256],'fss':[2400]}
    checks={Path(p).name:h for h,p in (l.split() for l in (folder/'outputs.sha256').read_text().splitlines())}
    assert len(checks)==10
    out={}
    for name,lens in splits.items():
        folds=[]
        batches=[]
        for fold,n in enumerate(lens):
            path=folder/f'{name}:{fold}.jsonl'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==checks[path.name]
            rows=list(map(json.loads,path.read_text().splitlines()))
            ids=[r['i'] for r in rows]
            cls=np.array([r['ids']['class_id'] for r in rows])
            labels,counts=np.unique(cls,return_counts=True)
            if full: assert ids==list(range(n))
            elif name=='partimagenet':
                assert ids==sorted(set(ids)) and (counts==4).all()
                source=folder.parents[1]/'exp007_artifacts/partimagenet_small_native_v3/episodes-1.jsonl'
                allrows=list(map(json.loads,source.read_text().splitlines()))
                assert set(labels)=={r['category'] for r in allrows}
                for r in rows:
                    item=allrows[r['i']]
                    assert r['ids']==dict(item,class_id=item['category'])
            else:
                assert ids==(list(range(0,n,15)) if name=='fss' else list(range(40)))
            z=np.array([[r['scores'][k] for k in modes] for r in rows],dtype=float)
            if z.shape==(len(rows),len(modes),2,2,1):
                z=z[...,0]  # Evaluator stores a singleton batch dimension.
            assert z.shape==(len(rows),len(modes),2,2) and np.isfinite(z).all()
            assert (z[:,:,0]<=z[:,:,1]).all() and (z>=0).all()
            assert (z[:,:,0,1]+z[:,:,1,0]==(640 if name=='paco_part' else 518)**2).all()
            scores=100*z[:,:,0,1]/np.maximum(1,z[:,:,1,1])
            batches.append(scores)
            sums=np.stack([z[cls==c].sum(0) for c in labels])
            table=dict(n=len(ids),classes=len(labels),sample_mean=scores.mean(0).round(4).tolist())
            if full:
                table['miou']=(100*sums[:,:,0,1]/np.maximum(sums[:,:,1,1],1)).mean(0).tolist()
                total=sums.sum(0)
                table['fb']=(100*total[:,0]/np.maximum(1,total[:,1])).mean(-1).tolist()
            folds.append(table)
        scores=np.concatenate(batches)
        d=scores[:,-1]-scores[:,0]
        result=dict(n=len(d),means=dict(zip(modes,scores.mean(0).round(4).tolist())),
                    vs_gf=[int((d>0).sum()),int((d==0).sum()),int((d<0).sum())],
                    paired_delta=round(float(d.mean()),4),folds=folds)
        if full:
            for m in ('miou','fb'):
                result[m]=dict(zip(modes,np.mean([f[m] for f in folds],0).round(4).tolist()))
        out[name]=result
    return out


if __name__=='__main__':
    assert sys.argv[2] in ('pilot','full')
    print(json.dumps(report(Path(sys.argv[1]),sys.argv[2]=='full')))
