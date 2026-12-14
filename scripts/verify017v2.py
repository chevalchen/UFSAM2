"""Support-conditioned candidate quality. Labels are used only by targets() and loss()."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train016 import load

MIX=list(range(16))
BOX=list(range(8))+list(range(16,20))+list(range(12,16))


def div(a,b):
    return a/b.clamp_min(1e-7)


def features(x,s,p,m):
    # Per-prompt candidates [prompts, candidates, patches]; no cross-prompt pooling.
    a=m.sum(-1)
    b=s.sum(-1,keepdim=True).expand_as(a)
    def summary(mask,signal):
        signal=signal.expand_as(mask)
        mass=mask.sum(-1)
        overlap=(signal*mask).sum(-1)
        z=signal.sum(-1)
        return [div(overlap,mass),div(overlap,z),div(2*overlap,z+mass),
                div((signal.square()*mask).sum(-1),mass),
                div((signal*(1-mask)).amax(-1),signal.amax(-1))]
    rel=div(p,p.amax(-1,keepdim=True))
    ring=F.max_pool2d(s.view(-1,1,37,37),5,1,2).flatten(1)*(1-s)
    fg,bg=[F.normalize(v@x[0],dim=-1) for v in (s,ring)]
    margin=((fg-bg)@x[1].T/.07).sigmoid()
    fixed=[a/1369,b/1369,a.log1p()/8,b.log1p()/8,div(a,a+b),
           (m*(1-m)).mean(-1),div(m.square().sum(-1),a)]
    for u in (p,rel,margin):
        fixed.extend(summary(m,u[:,None]))
    # Compute separate top-16 neighborhoods in each direction.
    sim=(x[1]@x[0].T)/.07
    def attend(logits,z):
        v,k=logits.topk(16,-1)
        return (z[...,k]*v.softmax(-1)).sum(-1)
    f=attend(sim,s)
    back=attend(sim.T,m)
    extra=summary(m,f[:,None])+summary(s[:,None].expand_as(m),back)
    # Distinguish many weak matches from a few confident matches.
    for u,w in [(f[:,None],m),(back,s[:,None].expand_as(m))]:
        for t in (.1,.3,.5,.7,.9):
            extra.append(div((w*(u>=t)).sum(-1),w.sum(-1)))
    return torch.stack(fixed+extra,-1)


def targets(y,m):
    i=(y[:,None]*m).sum((-1,-2))
    a,b=m.sum((-1,-2)),y.sum((-1,-2))[:,None]
    return torch.stack([div(i,a),div(i,b),div(i,a+b-i)],-1)


def getrow(cache,k,i,train):
    with np.load(cache/f'{k}-{i}.npz') as d:
        if k=='spin':
            x,s=d['x'],d['s']
        else:
            x,s,_,_=load(cache.parent.parent/'exp016_artifacts/cache1',k,i)
            s=s[:2]
        p,score=d['p'],d['score']
        m=np.unpackbits(d['masks'],axis=-1,count=518)
        y=np.unpackbits(d['gt'],axis=-1,count=518)
    x,s,p,m,y=[torch.as_tensor(v,device='cuda',dtype=torch.float32) for v in (x,s,p,m,y)]
    if train:
        # Shared 32-mask bank only for training, so flips refer to identical masks.
        m=m.flatten(0,1)[None].expand(2,-1,-1,-1)
    occ=F.avg_pool2d(m,14).flatten(2)
    z=features(x,s,p,occ)
    t=targets(y,m)
    if i==0:
        for j in range(len(s)):
            torch.testing.assert_close(features(x,s[j:j+1],p[j:j+1],occ[j:j+1]),z[j:j+1],rtol=1e-4,atol=3e-5)
    return z,t,torch.as_tensor(score,device='cuda')


def data(cache):
    start=time.monotonic()
    result={}
    for k,n in [('train',600),('siblings',600),('val',500),('spin',639)]:
        rows=[]
        for i in range(n):
            rows.append(getrow(cache,k,i,k in ('train','siblings')))
            if i%100==0: print(k,i,time.monotonic()-start,flush=True)
        result[k]=tuple(torch.stack(a) for a in zip(*rows))
        assert all(torch.isfinite(v).all() for v in result[k])
    return result

class Quality(nn.Module):
    def __init__(self,version):
        super().__init__()
        self.version=version
        self.net=nn.Sequential(nn.Linear(42,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),
                               nn.Linear(64,2),nn.Sigmoid())

    def forward(self,x):
        if self.version<=2:
            # Same parameter count. Duplicate base channels to fill the local feature slots.
            x=torch.cat([x[...,:22],x[...,:20]],-1)
        y=self.net(x)
        p,r=y.unbind(-1)
        score=y.mean(-1) if self.version==1 else div(p*r,p+r-p*r)
        return y,score


def flips(t):
    delta=t[...,None]-t[...,None,:]
    mask=(delta[:,0]*delta[:,1]<0)&(delta.abs().amin(1)>=.05)
    return delta.sign(),mask


def loss(net,x,t):
    y,score=net(x)
    if net.version==1:
        return F.mse_loss(score,t[...,2])
    cost=F.mse_loss(y,t[...,:2])
    if net.version==4:
        sign,keep=flips(t[...,2])
        g=sign*(score[...,None]-score[...,None,:])
        penalty=F.softplus(-g/.1).mean(1)
        cost=cost+.02*(penalty*keep).sum()/keep.sum().clamp_min(1)
    return cost


def fit(z,t,out,seed):
    rng=np.random.default_rng(seed)
    models={}
    opts={}
    for v in range(1,5):
        torch.manual_seed(seed)
        model=Quality(v).cuda()
        models[v]=model
        opts[v]=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    for epoch in range(8):
        costs=torch.zeros(4,device=z.device)
        for ids in rng.permutation(len(z)).reshape(-1,8):
            batch=torch.as_tensor(ids,device=z.device)
            x,y=z[batch],t[batch]
            for v,net in models.items():
                opt=opts[v]
                opt.zero_grad(set_to_none=True)
                cost=loss(net,x,y)
                cost.backward()
                opt.step()
                costs[v-1]+=cost.detach()
        assert torch.isfinite(costs).all()
        print('seed',seed,'epoch',epoch,(costs/150).tolist(),flush=True)
    for v,net in models.items():
        assert all(torch.isfinite(p).all() for p in net.parameters())
        torch.save(net.state_dict(),out/f'V{v}-{seed}.pt')
    return models


@torch.no_grad()
def evaluate(models,ds,out,seed):
    res={}
    for name in ('val','spin'):
        z,t,soft=ds[name]
        res[name+'_iou']=t[...,2].cpu().numpy()
        choices=[]
        for v in range(6):
            ids=BOX if v==5 else MIX
            scores=soft[:,:,ids] if v==0 else models[min(v,4)](z[:,:,ids])[1]
            assert torch.isfinite(scores).all()
            picks=torch.as_tensor(ids,device=z.device)[scores.argmax(-1)]
            choices.append(picks)
        res[name+'_pick']=torch.stack(choices).cpu().numpy()
    np.savez(out/f'pred-{seed}.npz',**res)


if __name__=='__main__':
    cache,out=map(Path,sys.argv[1:3])
    torch.set_num_threads(1)
    dataset=data(cache)
    z,t=[torch.cat([dataset[k][j] for k in ('train','siblings')]) for j in range(2)]
    keep=flips(t[...,2])[1]
    print('flips',int(keep.sum())//2,int(keep.any(-1).any(-1).sum()))
    print('params',sum(p.numel() for p in Quality(1).parameters()))
    for seed in range(3):
        evaluate(fit(z,t,out,seed),dataset,out,seed)
        print('done',seed,time.time(),flush=True)
