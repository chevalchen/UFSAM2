"""Exploratory two-branch replay. Recompute only episodes losing their old winner."""
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

from full019 import (PIN, SIZE, PREV, M, POOLS, build, prepare, restore, torch,
                     base, counts, pools, episodes, batches, ref)

# Order-preserving subsets, same score and tie-breaking.
KEEP = {4:(0,1),5:(1,3)}
for g,indices in KEEP.items():
    POOLS[g+2] = tuple(POOLS[g][j] for j in indices)


def source(full,job):
    files = sorted(full.glob('pin*.jsonl')) if job==PIN else [full/f'{job}.jsonl']
    rows = [json.loads(l) for f in files for l in f.open()]
    assert len(rows)==SIZE[job] and all(i==r[0] for i,r in enumerate(rows))
    return rows


def removed(r,g):
    return int(r[3][g-2][0])//4 not in KEEP[g]


@torch.inference_mode()
def replay(out,w):
    model = build()
    nets = [restore(out.parent/'t1','D0',k) for k in (M,'F1_0')]
    jobs = list(SIZE)
    for job in jobs:
        if jobs.index(job)%6!=w: continue
        rows = source(out.parent/'full1',job)
        need = {i for i,r in enumerate(rows) if any(removed(r,g) for g in KEEP)}
        group = 'extra1' if job in (PIN,'fss:0') else 'full1'
        old = [json.loads(l) for l in (PREV/group/f'{job}.jsonl').open()]
        ref.make_deterministic(0)
        stream = episodes(job,True,need if job==PIN else None)
        print(job,len(need))
        visited = set()
        with (out/f'{job}.jsonl').open('x') as f:
            for i,ids,y,q,s,m,_ in batches(r for r in stream if r[0] in need):
                assert old[i]['ids']==ids and i not in visited
                visited.add(i)
                sm,x = prepare(model,s,m,q)
                l = base(x)
                p = torch.cat([net(x,sm,l) for net in nets])
                masks = {}
                for g,h,pick,scores,_ in pools(model.predictor,p,[5,4,6,7],y.shape[-2:]):
                    assert torch.isfinite(scores).all()
                    if g in KEEP:
                        assert int(pick[0])==rows[i][3][g-2][0]
                    masks[g] = h[:1]
                d = counts(masks,y.cuda())
                for g in KEEP:
                    assert d[g]==rows[i][2][f'D0-{M}-G{g}']
                    if not removed(rows[i],g): assert d[g]==d[g+2]
                print(json.dumps([i,d[6],d[7]]),file=f,flush=True)
                model.clear()
        assert visited==need
        print('verified',job)


def finish(out):
    results = defaultdict(list)
    for job in SIZE:
        rows = source(out.parent/'full1',job)
        new = {i:[a,b] for i,a,b in map(json.loads,(out/f'{job}.jsonl').open())}
        assert set(new)=={i for i,r in enumerate(rows) if any(removed(r,g) for g in KEEP)}
        per = {}
        dropped = [0,0]
        for r in rows:
            i,c,d,_ = r
            orig = [d[f'D0-{M}-G{g}'] for g in KEEP]
            for g in KEEP: dropped[g-4]+=int(removed(r,g))
            per[c] = per.get(c,0)+np.array(orig+new.get(i,orig))[:,:,1,0]
        a = np.stack(list(per.values()))
        scores = (100*a[:,:,0]/np.maximum(1,a[:,:,1])).mean(0)
        results[job.split(':')[0]].append(dict(n=len(rows),replay=len(new),dropped=dropped,miou=scores.tolist()))
    summary = json.loads((out.parent/'full1/summary.json').read_text())['results']
    for ds,items in results.items():
        v = np.mean([it['miou'] for it in items],axis=0)
        for g in KEEP:
            assert abs(v[g-4]-summary[ds]['miou'][f'D0-{M}-G{g}'])<1e-8
        print(ds,v)
    (out/'summary.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    out = Path(sys.argv[1])
    if sys.argv[2]=='finish':
        finish(out)
    else:
        replay(out,int(sys.argv[2]))
