import sys,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from full019 import inputs,prepare,build,restore,base,JOBS,SIZE,PIN,ref,counts
from exp016v2 import plan,decode,rank,coordinates
from native020 import parent,center
from learn020 import features
E=Path('/data6/chensq/UFSAM2/exp020_artifacts')
H=E.parent/'exp019_artifacts/v2r1'
TAGS=['G7','T1_Area','V2_Support','V2_Area']

def heads():
    a=torch.load(E/'t1/models.pt',weights_only=True,map_location='cpu')
    b=torch.load(E/'v2b/weights.pt',weights_only=True,map_location='cpu')
    result=[]
    for (state,mu,sd),dim in zip([a['area'],b['mix','support'],b['mix','area']],[21,100,100]):
        net=nn.Sequential(nn.Linear(43,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,dim))
        net.load_state_dict(state)
        result.append((net.eval(),mu,sd))
    return result

def levels(nets,p,area,ps,pq):
    d=dict(p=p.cpu().numpy(),area=np.array([area],dtype=np.float32),ps=np.array([ps],dtype=np.float32),
           pq=np.array([pq],dtype=np.float32),sem=np.zeros((1,1369),np.float32),gr=np.zeros(1,np.float32),
           support=np.zeros((1,2,10),np.float32))
    x=features(d,'area')
    pairs=[]
    for i,(net,m,s) in enumerate(nets):
        z=x.copy()
        if i==1:z[:,15:]=0
        v=net(((torch.tensor(z)-m)/s).clip(-6,6))[0]
        assert torch.isfinite(v).all()
        l,r=(v[:10].argmax().item(),v[10:20].argmax().item()) if not i else divmod(v.argmax().item(),10)
        pairs.append([l,r+10])
    return pairs

def native(model,net,nets,q,s,m,size):
    sm,x=prepare(model,s,m,q)
    # Match EXP-019 V2 decoder batch geometry. Only row zero drives evaluation.
    l=base(x)
    p=torch.cat([head(x,sm,l) for head in net])
    pos,_,dense,_,_=plan(p,torch.ones_like(p))
    raw=[]
    a=decode(model.predictor,pos[:,[0,1,2]],[1]*3,None,raw)
    b=decode(model.predictor,pos[:,:1],[1],dense,raw)
    pick=torch.cat([rank(a,p)[0],rank(b,p)[0]],1)[0].argmax().item()
    z=torch.cat([a[:1],b[:1]],1)
    p=p[:1]
    hard=F.interpolate(torch.cat(raw,1)[:1,pick:pick+1].float(),size,mode='nearest')[:,0]
    point=torch.zeros_like(z[:,0])
    j=pos[0,0]
    point[0,j//37*14+7,j%37*14+7]=True
    pq=parent(z,point).float().mean().item()
    model.clear()
    src=F.interpolate(m.cuda(),1024,mode='nearest')[:,0]
    area=src.mean().item()
    ps=area
    if area:
        pr=model.predictor
        pr.set_image((s[0].permute(1,2,0)*255).round().byte().numpy())
        xy=torch.tensor(center(src[0]),device='cuda').float().reshape(1,1,2)
        logit=pr._predict(xy,torch.ones((1,1),device='cuda',dtype=torch.int),multimask_output=True,return_logits=True)[0]
        ps=parent(logit>0,src.bool()).float().mean().item()
        pr.reset_predictor()
    control=(area,ps,pq) if nets is None else levels(nets,p,area,ps,pq)
    return hard,pick,p[0].cpu().numpy(),pos[0,:3].tolist(),control

def controlled(pr,q,p,pos,pairs,size,tags=None):
    pr.set_image((q[0].permute(1,2,0)*255).round().byte().numpy())
    xy=((coordinates(torch.tensor([pos],device='cuda'))*14+7).float()*(1024/518)).round()
    rel=p/p.amax(1,keepdim=True).clamp_min(1e-6)
    dense=F.interpolate(((rel-.45)*12).reshape(-1,1,37,37),256,mode='bilinear',align_corners=False)
    masks={}
    scores={}
    for h in sorted(set(sum(pairs,[]))):
        pts=xy if h<10 else xy[:,:1]
        g=torch.tensor([[(h%10+1)/10]],device='cuda')
        low=pr._predict(pts,torch.ones(pts.shape[:2],dtype=torch.int,device='cuda'),
            mask_input=None if h<10 else dense,multimask_output=False,return_logits=True,gra=g)[0]
        assert torch.isfinite(low).all()
        a=(low>-1).float()
        scores[h]=rank(F.interpolate(a,518,mode='nearest').bool(),p)[0].item()
        masks[h]=F.interpolate(a,size,mode='nearest')[:,0]
    picks=[l if scores[l]>=scores[r] else r for l,r in pairs]
    return {k:masks[h] for k,h in zip(TAGS[1:] if tags is None else tags,picks)},picks

@torch.inference_mode()
def run(out,stage,smoke):
    torch.set_num_threads(1)
    if stage=='native':
        model=build()
        net=[restore(H.parent/'t1','D3',k) for k in ('F6_0','F1_0')]
        nets=heads()
    else:
        from scan020 import build_sam2,SAM2ImagePredictor,U
        pr=SAM2ImagePredictor(build_sam2('configs/unsamv2_small.yaml',str(U),apply_postprocessing=False).eval(),mask_threshold=-1)
    for key in ([JOBS[0],JOBS[4],'pin00','fss:0'] if smoke else JOBS):
        try:(out/f'{stage}-{key}.claim').touch(exist_ok=False)
        except FileExistsError:continue
        print(stage,key)
        job,expected,old,it=inputs(key)
        path=out/(key+'.partial')
        cache=out/(key+'.npz')
        if stage=='native': maps=[];positions=[];controls=[]
        else:
            with np.load(cache) as z:maps,positions,controls=[z[k] for k in ('p','pos','pairs')]
        start=time.monotonic()
        with (H/(key+'.jsonl')).open() as hist,path.open('x' if stage=='scan' else 'w') as f:
            for n,(i,ids,y,q,s,m,_) in enumerate(it):
                idx,c,prior,sel=json.loads(next(hist))
                assert i==idx==expected[n]==old[i]['i'] and old[i]['ids']==ids and c==ids['class_id']
                g=prior['F6_0-G7']
                if stage=='native':
                    h,pick,p,pos,pairs=native(model,net,nets,q,s,m,y.shape[-2:])
                    observed=counts({'G7':h},y.cuda())['G7']
                    assert observed==g and pick==sel[2],(key,i,'drift',observed,g,pick,sel[2])
                    maps.append(p);positions.append(pos);controls.append(pairs)
                else:
                    masks,picks=controlled(pr,q,torch.tensor(maps[n][None],device='cuda'),positions[n].tolist(),controls[n].tolist(),y.shape[-2:])
                    scores=counts(masks,y.cuda())
                    if n==0:
                        for k,v in masks.items():
                            assert scores[k]==[a.tolist() for a in ref.Evaluator.classify_prediction(v,{'query_mask':y.cuda()},device='cuda')]
                    print(json.dumps([i,c,dict(G7=g,**scores),[sel[2],*picks]]),file=f,flush=True)
                if n%100==0:print(key,n+1,round(time.monotonic()-start,1))
                if smoke and n==1:break
            assert n+1==(2 if smoke else len(expected))
        if stage=='native':
            np.savez(cache,p=maps,pos=positions,pairs=controls)
            path.rename(out/(key+'.native'))
        else:
            path.with_suffix('.meta').write_text(json.dumps(dict(n=n+1,sha=ref.sha(path))))
            path.rename(path.with_suffix('.jsonl'))

def summarize(out,TAGS=TAGS,contrasts=None):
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
                assert 0<=selected[0]<8 and all(0<=p<20 for p in selected[1:])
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
        for k in TAGS[1:]: compare(k,'G7')
        if contrasts is None:
            compare('V2_Area','V2_Support')
            compare('V2_Area','T1_Area')
        else:
            for left,right in contrasts: compare(left,right)
        result[ds] = dict(n=sum(SIZE[j] for j in jobs),miou=miou,folds=dict(zip(TAGS,v.T.tolist())),
            fb=dict(zip(TAGS,np.mean([folds[j][1] for j in jobs],axis=0))),paired=pairs)
        print(ds,miou)

    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    out=Path(sys.argv[1])
    if sys.argv[2]=='report':summarize(out)
    else:run(out,sys.argv[2],sys.argv[3]=='smoke')
