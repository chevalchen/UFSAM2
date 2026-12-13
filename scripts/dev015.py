"""Fit only added heads. Select representatives before external evaluation."""
import sys,json,time,hashlib
from pathlib import Path
from sgra015 import *
from cache015 import ART,datasets,images


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def train(d,out,mode,smoke):
    torch.manual_seed(0)
    net=Head(mode)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=.01)
    losses=[]
    start=time.monotonic()
    skipped=0
    for i in range(16 if smoke else 600):
        with np.load(d/'regions'/f'train-{i}.npz') as a:
            pair=[(tensors(a,j),torch.from_numpy(a[j+'gt'])) for j in '01']
        skipped+=sum(not len(r['x']) or not r['ok'] for r,_ in pair)
        losses.append(step(net,opt,pair))
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.parameters())
    record=dict(seconds=time.monotonic()-start,params=sum(p.numel() for p in net.parameters()),skipped=skipped,loss=losses)
    if not smoke:
        path=out/(mode+'.pt')
        torch.save(net.state_dict(),path)
        record['sha']=sha(path)
    print(mode,len(losses),record['params'],record['seconds'],losses[-1])
    return net.eval(),record


def mean(mask,x):
    return float(x[mask].mean()) if mask.any() else 0.


@torch.no_grad()
def evaluate(d,out,heads):
    old={(r['i'],r['slot']):r for p in (ART/'b2').glob('[01].jsonl') for r in map(json.loads,p.open())}
    vals={m:[] for m in MODES}
    timings={m:[] for m in MODES}
    curves=[]
    response={m:[] for m in MODES}
    fallback=empty=0
    for i in range(500):
        with np.load(d/'regions'/f'val-{i}.npz') as a:
            par=torch.from_numpy(a['parent'])
            pred={m:[] for m in MODES}
            truth=[]
            for j in '01':
                r=tensors(a,j)
                gt=torch.from_numpy(a[j+'gt'])
                truth.append(gt)
                fallback+=int(not r['ok'])
                empty+=int(not len(r['x']))
                curves.append(a[j+'curve'])
                for m in MODES:
                    t=time.perf_counter()
                    p=predict(r,m,heads)
                    timings[m].append(time.perf_counter()-t)
                    assert not (p&(r['z']<0)).any()
                    pred[m].append(p)
                    iou=float((p&gt).sum()/(p|gt).sum().clamp_min(1))
                    if m=='B0':assert iou==old[i,int(j)]['single']['iou']
                    neg=par&~gt
                    vals[m].append([iou,float((p&neg).sum()/neg.sum().clamp_min(1)),
                        float((gt&~p).sum()/gt.sum().clamp_min(1)),int((p&~gt).sum()),int(p.sum()),int(gt.sum()),int((gt&~p).sum())])
            for m in MODES:
                for j in (0,1):
                    exclusive=truth[j]&~truth[1-j]
                    response[m].append(float((pred[m][j].float()-pred[m][1-j].float())[exclusive].mean()) if exclusive.any() else None)
    wp=np.array([old[i,0]['pair'][2]==-1 for i in range(500)])
    groups=[wp[:,None]&[True,False],wp[:,None]&[False,True],np.broadcast_to(~wp[:,None],(500,2))]
    base=np.array(vals['B0'])[:,0].reshape(500,2)
    best=np.array([old[i,j]['best'] for i in range(500) for j in range(2)]).reshape(500,2)
    used=np.array([old[i,j]['used_best'] for i in range(500) for j in range(2)]).reshape(500,2)
    both=lambda v:v.min(1)>=.5
    union=(used>=.5)&(base<.5)&~groups[0]
    lost=~wp&both(best)&~both(base)
    saved=groups[0]&(base>=.5)&(best<.5)
    assert (union.sum(),lost.sum(),saved.sum())==(142,38,33)
    fixed=dict(union=np.argwhere(union).tolist(),lost=np.flatnonzero(lost).tolist(),saved=np.argwhere(saved).tolist())
    result={}
    def metrics(v):
        return dict(iou=[100*mean(mask,v) for mask in groups],
                    both=[int(both(v)[mask].sum()) for mask in (wp,~wp)])
    for m in MODES:
        arr=np.array(vals[m]).reshape(500,2,-1)
        v=arr[:,:,0]
        a=metrics(v)
        changes=[]
        for mask in [wp,~wp]:
            changes.append([np.flatnonzero(mask&both(v)&~both(base)).tolist(),np.flatnonzero(mask&~both(v)&both(base)).tolist()])
        new=(v<.5)&(base>=.5)
        delta=np.array(response[m],float).reshape(500,2)
        a.update(recover=[int((v[union]>=.5).sum()),int(both(v)[lost].sum()),int((v[saved]>=.5).sum())],
                 changes=changes,new=np.argwhere(new).tolist(),broken=[int(new[g].sum()) for g in groups],
                 leak=[100*mean(g,arr[:,:,1]) for g in groups[1:]],miss=[100*mean(g,arr[:,:,2]) for g in groups],
                 fp=100*arr[:,:,3].sum()/max(1,arr[:,:,4].sum()),fn=100*arr[:,:,6].sum()/arr[:,:,5].sum(),
                 response=[float(100*np.nanmean(delta[mask])) for mask in [wp,~wp]],
                 ms=1000*np.mean(timings[m]))
        result[m]=a
        print(m,a['iou'],a['both'],a['recover'])
    oracle={}
    c=np.array(curves).reshape(500,2,5,2)
    for k,n in enumerate([0,256,128,64,32]):
        oracle[n]=dict(**metrics(c[:,:,k,1]),exceed=int((c[:,:,k,0]>n).sum()) if n else 0,
                       counts=np.percentile(c[:,:,k,0],[50,95,100]).tolist())
    allpool=np.array([old[i,j]['region']['iou'] for i in range(500) for j in (0,1)]).reshape(500,2)
    oracle['all']=metrics(allpool)
    def choose(names):
        passed=[m for m in names if result[m]['iou'][0]>=61.96 and result[m]['both'][0]>=58]
        if not passed:return [max(names,key=lambda m:result[m]['iou'][2]),False]
        return [max(passed,key=lambda m:(result[m]['both'][1],result[m]['iou'][2],-result[m]['ms'])),True]
    selected=[choose(MODES[1:5]),choose(MODES[5:])]
    print('selected',selected)
    (out/'results.json').write_text(json.dumps(dict(metrics=result,oracle=oracle,selected=selected,fixed=fixed,empty=empty,fallback=fallback)))
    (out/'prompts.json').write_text(json.dumps(dict(vals=vals,response=response,curves=c.tolist(),times=timings)))


def audit(out):
    ids=images(datasets()[1])
    overlap={}
    for path in sorted((ART/'c2').glob('paco_part:*.jsonl')):
        rows=[json.loads(l)['ids'] for l in path.open()]
        def num(p):return int(Path(p).stem)
        query=[num(x['query']) in ids for x in rows]
        support=[num(x['supports'][0]) in ids for x in rows]
        overlap[path.stem]=[sum(query),sum(support),sum(a or b for a,b in zip(query,support))]
    (out/'audit.json').write_text(json.dumps(overlap))
    print(overlap)


if __name__=='__main__':
    d,out=map(Path,sys.argv[1:3])
    torch.set_num_threads(1)
    tests()
    audit(out)
    nets={}
    records={}
    for smoke in [True,False]:
        for m in ('M1','M2','M3'):
            nets[m],records[m]=train(d,out,m,smoke)
    (out/'training.json').write_text(json.dumps(records))
    evaluate(d,out,nets)
