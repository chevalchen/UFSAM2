"""SGRA heads. Inputs deliberately exclude both evaluation masks and task IDs."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

MODES='B0 B1 B2 B3 B4 M1 M2 M2-ind M3'.split()
FIELDS='z x edge frac jac cos ok vote pixel'.split()


def tensors(d,prefix=''):
    return {k:torch.as_tensor(d[prefix+k]) for k in FIELDS}


def mlp(n,out):
    return nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,out))


def joint(x,edge,frac,jac,net):
    i,j=edge
    def logits(a,b,f):
        return net(torch.cat([x[a],x[b],x[a]-x[b],f.T,jac[:,None]],1))
    return (logits(i,j,frac).softmax(1)+logits(j,i,frac.flip(0)).softmax(1)[:,[0,2,1,3]])/2


def scatter(values,index,n):
    return values.new_zeros(n).index_add(0,index,values)


def propagate(u,edge,frac,same):
    i,j=edge.flatten(),edge.flip(0).flatten()
    w=(frac*same).flatten()
    denom=1+scatter(w,i,len(u))
    z=u
    for _ in range(3):
        z=(u+scatter(w*z[j],i,len(u)))/denom
    return z


def render(z,s):
    return torch.cat([s,s.new_zeros(1)])[z.long()]


class Head(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.node=mlp(11,1)
        if mode!='M1':
            self.relation=mlp(36,4)

    def forward(self,d,ind=False):
        x,e,f=d['x'],d['edge'],d['frac']
        logits=self.node(x).flatten()
        u=logits.sigmoid()
        p=None
        if self.mode=='M1':
            a,b=u[e]
            same=1-a*(1-b)-(1-a)*b
        else:
            p=joint(x,e,f,d['jac'],self.relation)
            a,b=p[:,2]+p[:,3],p[:,1]+p[:,3]
            count=torch.bincount(e.flatten(),minlength=len(x))
            avg=scatter(torch.cat([a,b]),e.flatten(),len(x))/count.clamp_min(1)
            u=torch.where(count>0,(u+avg)/2,u)
            same=1-a*(1-b)-(1-a)*b if ind else 1-p[:,1]-p[:,2]
        return propagate(u,e,f,same),logits,p


def predict(d,mode,heads):
    z=d['z']
    if mode=='B0' or not d['ok'] or not len(d['x']):return z>=0
    if mode=='B1':return d['vote']
    if mode=='B2':return d['pixel']
    diff=d['x'][:,3]
    if mode=='B3':s=(diff>=0).float()
    elif mode=='B4':s=propagate((diff/.07).sigmoid(),d['edge'],d['frac'],d['cos'])
    else:s=heads[mode.split('-')[0]](d,mode=='M2-ind')[0]
    return render(z,s)>=.5


def objective(net,d,gt):
    if not d['ok'] or not len(d['x']):return None,None
    z=d['z'].long()
    n=len(d['x'])
    area=torch.bincount(z.flatten()+1,minlength=n+1)[1:].float()
    tp=torch.bincount(z[gt]+1,minlength=n+1)[1:].float()
    y=tp/area
    prob,logits,p=net(d)
    loss=F.binary_cross_entropy_with_logits(logits,y)+1-(2*(prob*tp).sum()+1)/((prob*area).sum()+gt.sum()+1)
    if p is not None and len(p):
        a,b=y[d['edge']]
        soft=torch.stack([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b],1)
        ce=-(soft*p.clamp_min(1e-9).log()).sum(1)
        ids=soft.argmax(1)
        loss=loss+.2*torch.stack([ce[ids==k].mean() for k in ids.unique()]).mean()
    return loss,render(z,prob) if net.mode=='M3' else None


def step(net,opt,pair):
    opt.zero_grad()
    losses,preds=zip(*(objective(net,d,t) for d,t in pair))
    valid=[v for v in losses if v is not None]
    if not valid:return 0.
    loss=sum(valid)/2
    if net.mode=='M3' and len(valid)==2:
        delta=pair[1][1].float()-pair[0][1].float()
        err=(preds[1]-preds[0]-delta).abs()
        loss=loss+.1*torch.stack([err[k].mean() for k in (delta!=0,delta==0) if k.any()]).mean()
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    return float(loss.detach())


def tests():
    torch.manual_seed(0)
    heads={m:Head(m) for m in ['M1','M2','M3']}
    d=dict(x=torch.randn(3,11),edge=torch.tensor([[0,1],[1,2]]),frac=torch.tensor([[1.,.4],[.6,1.]]),
           jac=torch.ones(2),cos=torch.ones(2),z=torch.tensor([[-1,0],[1,2]]),ok=True)
    d.update(vote=d['z']>=0,pixel=d['z']>=0)
    a=heads['M2'](d)
    b=heads['M2'](dict(d,edge=d['edge'].flip(0),frac=d['frac'].flip(0)))
    torch.testing.assert_close(a[2],b[2][:,[0,2,1,3]])
    torch.testing.assert_close(a[0],b[0])
    assert not torch.equal(predict(d,'B3',heads),predict(dict(d,x=-d['x']),'B3',heads))
    for n in [0,1]:
        z=torch.full((2,2),n-1)
        sample=dict(d,x=d['x'][:n],z=z,edge=d['edge'][:,:0],frac=d['frac'][:,:0],
                    jac=torch.empty(0),cos=torch.empty(0),vote=z>=0,pixel=z>=0)
        for m in MODES:
            assert torch.equal(predict(dict(sample,ok=False),m,heads),z>=0)
            assert not (predict(sample,m,heads)&(z<0)).any()
        if n:
            net=heads['M2']
            torch.testing.assert_close(net(sample)[0],net.node(sample['x']).flatten().sigmoid())
    print('unit tests passed')


if __name__=='__main__':tests()
