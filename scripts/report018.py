"""Aggregate exact intersections/unions by part class and parent. No test data."""
import numpy as np
from train018 import json,Path,sys,ARMS


def collect(bank,out,smoke):
    freq=json.loads((bank/'audit.json').read_text())['arms']['D0']['targets']
    res={}
    for name in 'ABCH':
        ds=json.loads((bank/f'{name}.json').read_text())
        rows=ds['rows']
        records={}
        for j in ([-1] if smoke else range(6)):
            for line in (out/f'{name}-{j}.jsonl').open():
                i,area,a=json.loads(line)
                assert i not in records and (smoke or i%6==j)
                records[i]=(area,a)
        n=2 if smoke else len(rows)
        assert sorted(records)==list(range(n))
        y,v=map(np.array,zip(*(records[i] for i in range(n))))
        assert v.shape==(n,6 if smoke else 36,len(rows[0])-2,5)
        assert (v[...,0]<=v[...,1]).all()
        scores=v[...,0]/np.maximum(1,v[...,1])
        assert ((scores>=.5)<=v[...,3]).all()
        ids=np.array([r[2:] for r in rows[:n]])
        parent=np.array([ds['parents'][str(r[0])]['category'] for r in rows[:n]])
        groups={'whole':ids[:,0]==-1,'swap':ids[:,0]!=-1} if name in 'AB' else {'part':ids[:,0]!=-1}
        for group,idx in groups.items():
            if not idx.any(): continue
            block=res[name+'_'+group]={}
            for k in range(v.shape[1]):
                success=(scores[idx,k]>=.5).all(-1)
                z=v[idx,k]
                line=dict(n=len(z),success=int(success.sum()),reachable=int(z[:,:,3].all(-1).sum()),
                          hit=int(z[:,:,2].all(-1).sum()),iou=(100*scores[idx,k].mean(0)).tolist())
                if name in 'CH':
                    def macro(labels,mask=idx):
                        vals=[]
                        for c in np.unique(labels[mask]):
                            tp,u=v[mask&(labels==c),k,0,:2].sum(0)
                            vals.append(tp/max(1,u))
                        return 100*float(np.mean(vals)) if vals else None
                    cls=ids[:,0]
                    f=np.array([freq.get(str(i),0) for i in cls])
                    line.update(part_macro=macro(cls),parent_macro=macro(parent),
                                by_freq=[macro(cls,m) for m in (f==0,(f>=1)&(f<=2),(f>=3)&(f<=5),f>=6)],
                                by_area=[macro(cls,m) for m in (y[:,0]<.02*518**2,
                                (y[:,0]>=.02*518**2)&(y[:,0]<.1*518**2),y[:,0]>=.1*518**2)])
                block.setdefault(ARMS[k//3],[]).append(line)
    if smoke: return
    candidates={}
    for a in ARMS[1:]:
        flags={}
        for g,key in [('C_part','part_macro'),('B_swap','success'),('B_whole','success'),('B_whole','iou')]:
            def vals(arm):
                return np.array([t[key] for t in res[g][arm]])
            delta=vals(a)-vals('D0')
            if key=='iou': delta=delta[:,0]
            flags[g+'_'+key]=bool(delta.mean()>=0 if g=='B_whole' else delta.mean()>0 and (delta>0).sum()>=2)
        candidates[a]=flags
    (out/'summary.json').write_text(json.dumps(dict(results=res,checks=candidates),allow_nan=False))


if __name__=='__main__':
    collect(Path(sys.argv[1]),Path(sys.argv[2]),len(sys.argv)>3)
