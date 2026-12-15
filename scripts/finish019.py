"""Verify historical intersections, paired class sensitivity and per-episode diagnostics."""
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from full019 import design, PREV, SIZE, JOBS, PIN, M, ARMS, ref


def fold(out,job,tags):
    totals = {}
    shards = [k for k in JOBS if k.startswith('pin')] if job==PIN else [job]
    group = 'extra1' if job in (PIN,'fss:0') else 'full1'
    hist = (PREV/group/f'{job}.jsonl').open()
    n = 0
    extra = []
    for shard in shards:
        path = out/f'{shard}.jsonl'
        meta = json.loads(path.with_suffix('.meta').read_text())
        assert meta['sha']==ref.sha(path)
        begin = n
        for line in path.open():
            i,c,d,diag = json.loads(line)
            old = json.loads(next(hist))
            assert n==i==old['i'] and c==old['ids']['class_id']
            assert set(d)==set(tags)
            for a in ARMS:
                assert d[f'{a}-{M}-G5']==old['scores'][a+'-0']
            x = np.array([d[k] for k in tags],dtype=np.int64).reshape(len(tags),2,2)
            assert (x>=0).all() and (x[:,0]<=x[:,1]).all()
            totals[c] = totals.get(c,0)+x
            di = np.array(diag)
            assert di.shape==(4,5) and np.isfinite(di).all()
            part = x[[tags.index(f'D0-{M}-G{g}') for g in range(2,6)]]
            sel = part[:,0,1]/np.maximum(part[:,1,1],1)
            assert (di[:,1:].max(1)+1e-6>=sel).all()
            extra.append(np.column_stack([di,sel]))
            n+=1
        assert n-begin==meta['n']
    assert n==SIZE[job] and not hist.readline()
    hist.close()
    x = np.stack([totals[c] for c in sorted(totals)])
    per = x[:,:,0,1]/np.maximum(1,x[:,:,1,1])*100
    y = x.sum(0)
    fb = (y[:,0]/np.maximum(1,y[:,1])).mean(1)*100
    return per,fb,np.stack(extra)


def summarize(out):
    lock = json.loads((out/'lock.json').read_text())
    tags = sorted({f'{a}-{k}-G{g}' for a,keys,gs in design(lock) for k in keys for g in gs})
    result = dict(lock=lock,results={})
    rng = np.random.default_rng(190)
    for ds in ('pascal_part','paco_part','partimagenet','fss'):
        jobs = [k for k in SIZE if k.startswith(ds+':')]
        folds = [fold(out,job,tags) for job in jobs]
        v = np.stack([p.mean(0) for p,b,d in folds])
        fb = np.mean([b for p,b,d in folds],axis=0)
        diag = np.concatenate([d for p,b,d in folds])
        stats = result['results'][ds] = dict(n=len(diag),classes=[len(p) for p,b,d in folds],
            miou=dict(zip(tags,v.mean(0))),fb=dict(zip(tags,fb)),folds=dict(zip(tags,v.T.tolist())),
            diagnosis={},paired={})
        for j,g in enumerate(range(2,6)):
            z = diag[:,j]
            good = z[:,1:5]>=.5
            stats['diagnosis'][f'G{g}'] = dict(selected=z[:,5].mean()*100,oracle=z[:,1:5].max(1).mean()*100,
                success=float((z[:,5]>=.5).mean()*100),reachable=float(good.any(1).mean()*100),
                unique_pct=(100*(good & (good.sum(1,keepdims=True)==1)).mean(0)).tolist(),
                chosen_pct=(100*np.bincount(z[:,0].astype(int)//4,minlength=4)/len(z)).tolist())
        fbkey,gb = lock['fb'],lock['gb']
        contrasts = {}
        for a in ARMS:
            c0,c1,c2,c3 = [f'{a}-{k}-G{g}' for k,g in [(fbkey,gb),(M,gb),(fbkey,5),(M,5)]]
            for key,x,y in [('M1_base',c1,c0),('M1_mix',c3,c2),('MIX_base',c2,c0),('MIX_m1',c3,c1),
                            ('total',c3,c0),('vs_dense',c3,f'{a}-{M}-G4')]:
                contrasts[a+'_'+key] = {x:1,y:-1}
            contrasts[a+'_interaction'] = {c3:1,c1:-1,c2:-1,c0:1}
        for k in tags:
            if k.startswith('D0-') and k!='D0-F6_0-G5':
                contrasts[k] = {'D0-F6_0-G5':1,k:-1}
        weights = np.array([[w.get(k,0) for k in tags] for w in contrasts.values()])
        per = [p@weights.T for p,b,d in folds]
        samples = np.zeros((10000,len(contrasts)))
        for p in per:
            for i in range(0,10000,200):
                samples[i:i+200] += p[rng.integers(len(p),size=(200,len(p)))].mean(1)/len(per)
        bounds = np.percentile(samples,[2.5,97.5],axis=0)
        for j,k in enumerate(contrasts):
            stats['paired'][k] = dict(delta=float((weights@v.mean(0))[j]),
                 interval=bounds[:,j].tolist(),wins=int((np.concatenate(per)[:,j]>0).sum()))
        print(ds,len(diag),stats['miou'])
    (out/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2))


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
