import json,time,sys
from pathlib import Path
from multiprocessing import Pool
import torch
from torch import nn
import torch.nn.functional as F
from actions015 import *


def cache(job):
    v,i=job
    path=v/f'actions/{i}.npz'
    if path.exists():return
    rng=np.random.default_rng(i)
    data=[]
    with np.load(v.parent/f'raw/train-{i}.npz') as d:
        f=d['features']
        mapping=correspondence(f)
        evidence=[Evidence(f,d[j+'support'],mapping) for j in '01']
        for j in '01':
            m,used=unpack(d,j)
            u=m[used].any(0)
            edges=hierarchy(m,used)
            state=u
            for step in range(2):
                ops=actions(m,used,state,edges,plus=bool(step))
                if not ops:break
                pair=[]
                for k,e in enumerate(evidence):
                    x,g=e.features(m,u,state,ops)
                    y=labels(m,u,state,ops,d[str(k)+'gt'])
                    pair.append(np.column_stack([x.reshape(len(x),-1),g,y]))
                data.append(np.stack(pair))
                state=apply(m,u,state,ops[rng.integers(len(ops))])
    np.savez(path,*data)
    print(i,flush=True)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(1024,64)
        self.head=nn.Sequential(nn.Linear(9*64+8,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1))

    def forward(self,x,g):
        s,n,c,d,m=self.proj(x).unbind(-2)
        return self.head(torch.cat([s,n,c,d,m,s-d,s*d,c-d,c*d,g],-1)).squeeze(-1)


def loss(net,kind,batch):
    x=batch[...,:5120].reshape(2,-1,5,1024)
    g=batch[...,5120:5128].clone()
    if kind=='noRev':g[...,-2:]=0
    p=net(x,g)
    if kind=='H2':return F.mse_loss(p,batch[...,-3])
    p=p[:,:-1]
    if kind=='H4':return F.binary_cross_entropy_with_logits(p,batch[:,:-1,-2])
    y=batch[:,:-1,-1]
    err=F.smooth_l1_loss(p,y,beta=.05,reduction='none')+.2*(y!=0)*F.binary_cross_entropy_with_logits(p/.05,(y>0).float(),reduction='none')
    total=torch.stack([err[k].mean() for k in [y>0,y<0,y==0] if k.any()]).mean()
    if kind in ('pair','noRev'):
        sign=(y[0]-y[1]).sign()
        if sign.any():total=total+.2*F.softplus(-sign*(p[0]-p[1])/.05)[sign!=0].mean()
    return total


def train(v,seed,names):
    torch.set_num_threads(1)
    for count in [16,600]:
        models={}
        opts={}
        times=dict.fromkeys(names,0.)
        counts=np.zeros(4,int)
        for k in names:
            torch.manual_seed(seed)
            models[k]=Net()
            opts[k]=torch.optim.AdamW(models[k].parameters(),lr=1e-4,weight_decay=.01)
        for i in range(count):
            with np.load(v/f'actions/{i}.npz') as data:
                batches=[torch.from_numpy(data[k]) for k in data]
            if not batches:counts[3]+=1;continue
            for b in batches:
                y=b[:,:-1,-1]
                counts[:3]+=[int((y>0).sum()),int((y<0).sum()),int((y[0]*y[1]<0).sum())]
            for k,net in models.items():
                t=time.monotonic()
                opt=opts[k]
                opt.zero_grad()
                value=torch.stack([loss(net,k,b) for b in batches]).mean()
                assert torch.isfinite(value)
                value.backward()
                opt.step()
                times[k]+=time.monotonic()-t
        print(seed,count,counts,times,sum(x.numel() for x in net.parameters()),flush=True)
    for k,net in models.items():
        with (v/f'{k}-{seed}.pt').open('xb') as file:torch.save(net.state_dict(),file)


if __name__=='__main__':
    v=Path(sys.argv[1])
    if sys.argv[2]=='cache':
        with Pool(8) as pool:pool.map(cache,[(v,i) for i in range(600)],chunksize=1)
    else:train(v,int(sys.argv[2]),sys.argv[3:])
