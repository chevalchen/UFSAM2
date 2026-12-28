"""EXP-019 V2. Reuse the D3 episode order and paired decoder implementation."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from full019 import JOBS, SIZE, PIN, M, prepare, inputs, counts, ref
from train019 import torch, fit, restore, build, base
from pool019 import POOLS, pools

POOLS[6] = ('d25','d45')
POOLS[7] = ('123','d45')
HEADS = (M,'F1_0','F7_0','F3_0')
GROUPS = (5,4,7,6)
TAGS = [k+'-G'+str(g) for k in HEADS for g in GROUPS]


def network(out,k):
    return restore(out if k=='F7_0' else out.parent/'t1','D3',k)


@torch.inference_mode()
def evaluate(out,w,smoke):
    model = build()
    nets = {k:network(out,k) for k in HEADS}
    for key in JOBS:
        if smoke:
            if key!=[JOBS[0],JOBS[4],'fss:0','pin00'][w]:
                continue
        else:
            try:
                (out/f'{key}.claim').touch(exist_ok=False)
            except FileExistsError:
                continue
        job,expected,old,stream = inputs(key)
        start = time.monotonic()
        path = out/(('smoke-' if smoke else '')+key+'.partial')
        print('start',key)
        with path.open('x') as dst, (out.parent/'full1'/f'{key}.jsonl').open() as prior:
            for n,(i,ids,y,q,s,m,_) in enumerate(stream):
                idx,c,original,_ = json.loads(next(prior))
                assert i==idx==expected[n]==old[i]['i'] and ids==old[i]['ids'] and ids['class_id']==c
                sm,x = prepare(model,s,m,q)
                l = base(x)
                masks,checks,picks = {},[],{}
                for keys in (HEADS[:2],HEADS[2:]):
                    p = torch.cat([nets[k](x,sm,l) for k in keys])
                    for g,h,pick,score,_ in pools(model.predictor,p,GROUPS,y.shape[-2:]):
                        checks.append(torch.isfinite(score).all())
                        for j,k in enumerate(keys):
                            tag = f'{k}-G{g}'
                            masks[tag] = h[j:j+1]
                            picks[tag] = pick[j]
                assert torch.stack(checks).all()
                truth = y.cuda()
                results = counts(masks,truth)
                selected = torch.stack([picks[k] for k in TAGS]).tolist()
                for k in HEADS[:2]:
                    for g in (4,5):
                        tag = f'{k}-G{g}'
                        assert original['D3-'+tag]==results[tag],(key,i,tag,'drift')
                if n==0:
                    for tag,v in masks.items():
                        assert results[tag]==[a.tolist() for a in ref.Evaluator.classify_prediction(
                            v,{'query_mask':truth},device=truth.device)]
                print(json.dumps([i,c,results,selected]),file=dst,flush=True)
                model.clear()
                if n%100==0:
                    print(key,n+1,round(time.monotonic()-start,1),torch.cuda.max_memory_allocated())
                if smoke and n==1:
                    stream.close()
                    break
            if not smoke:
                assert n+1==len(expected) and not prior.readline()
        if smoke:
            assert n==1
            print('smoke-ok',key)
            return
        meta = dict(n=n+1,worker=w,sha=ref.sha(path),seconds=time.monotonic()-start)
        path.with_suffix('.meta').write_text(json.dumps(meta))
        path.rename(path.with_suffix('.jsonl'))
        del old


def summarize(out):
    folds = {}
    for job,size in SIZE.items():
        keys = [k for k in JOBS if k.startswith('pin')] if job==PIN else [job]
        totals = {}
        n = 0
        for k in keys:
            path = out/f'{k}.jsonl'
            meta = json.loads(path.with_suffix('.meta').read_text())
            assert meta['sha']==ref.sha(path)
            begin = n
            for line in path.open():
                i,c,d,selected = json.loads(line)
                assert i==n and set(d)==set(TAGS) and len(selected)==len(TAGS)
                assert all(0<=p<4*len(POOLS[int(t[-1])]) for p,t in zip(selected,TAGS))
                z = np.array([d[t] for t in TAGS],dtype=np.int64).reshape(len(TAGS),2,2)
                assert (z>=0).all() and (z[:,0]<=z[:,1]).all()
                totals[c] = totals.get(c,0)+z
                n+=1
            assert n-begin==meta['n']
        assert n==size
        x = np.stack([totals[c] for c in sorted(totals)])
        a = x.sum(0)
        folds[job] = (100*x[:,:,0,1]/np.maximum(1,x[:,:,1,1]),(100*a[:,0]/np.maximum(1,a[:,1])).mean(1))
    result = {}
    rng = np.random.default_rng(1902)
    for ds in ('pascal_part','paco_part','partimagenet','fss'):
        jobs = [k for k in SIZE if k.startswith(ds+':')]
        v = np.stack([folds[k][0].mean(0) for k in jobs])
        miou = dict(zip(TAGS,v.mean(0)))
        boot = np.zeros((10000,len(TAGS)))
        for job in jobs:
            p = folds[job][0]
            for i in range(0,10000,200):
                boot[i:i+200] += p[rng.integers(len(p),size=(200,len(p)))].mean(1)/len(jobs)
        pairs = {}
        def compare(left,right):
            i,j = TAGS.index(left),TAGS.index(right)
            pairs[left+' vs '+right] = dict(delta=miou[left]-miou[right],
                folds=(v[:,i]-v[:,j]).tolist(),interval=np.percentile(boot[:,i]-boot[:,j],[2.5,97.5]).tolist())
        for k in HEADS:
            for g in (5,6):
                compare(f'{k}-G7',f'{k}-G{g}')
        for g in GROUPS:
            compare(f'F7_0-G{g}',f'F6_0-G{g}')
        for k in (M,'F7_0'):
            for j in ('F1_0','F3_0'):
                compare(k+'-G7',j+'-G7')
        compare('F7_0-G7','F6_0-G5')
        result[ds] = dict(n=sum(SIZE[j] for j in jobs),miou=miou,folds=dict(zip(TAGS,v.T.tolist())),
            fb=dict(zip(TAGS,np.mean([folds[j][1] for j in jobs],axis=0))),paired=pairs)
        print(ds,miou)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==1
    out,mode = Path(sys.argv[1]),sys.argv[2]
    if mode=='train':
        fit(out,'D3',[M,'F7_0'])
    elif mode=='finish':
        summarize(out)
    else:
        assert mode in ('smoke','formal')
        evaluate(out,int(sys.argv[3]),mode=='smoke')
