"""EXP-016. Each prediction sees a single support mask. Pairing is loss-only."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES = ('M1','M2','M3','M4','M5','M6','M7','Aux')


def base(x):
    return (x[1] @ x[0].T) / .07


def read(att, m, parent=None):
    p = (att @ m.unsqueeze(-1)).squeeze(-1)
    if parent is not None:
        ps,pq = parent
        p = p * (.5 + .5 * (att @ ps)) * pq
    return p


class Head(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.dynamic = mode in ('M3','M4','M5','M6','M7','Aux')
        self.context = mode in ('M2','M4','M5','M7')
        self.aux = self.context or mode=='Aux'
        self.embed = nn.Sequential(nn.Linear(1024,64,bias=False), nn.LayerNorm(64))
        self.gate = nn.Linear(64,64)
        self.parent = nn.Linear(64,1)

    def forward(self,x,m,logits):
        z = self.embed(x)
        parent = self.parent(z).squeeze(-1).sigmoid()
        s,q = F.normalize(z,dim=-1)
        # Fixed control uses global support context, independent of requested mask.
        w = m if self.dynamic else torch.ones_like(m)
        proto = (w @ z[0]) / w.sum(-1,keepdim=True).clamp_min(1e-6)
        metric = 1 + .9*self.gate(proto).tanh()
        delta = (q[None] * metric[:,None]) @ s.T
        att = (logits[None] + 8*delta).softmax(-1)
        return read(att,m,parent if self.context else None),parent


def seg(p,t):
    bce = F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),t)
    return bce + 1-((2*(p*t).sum(-1)+1)/((p+t).sum(-1)+1)).mean()


def contrast(p,y,paired):
    w = (y-y.flip(0)).relu()
    # Same exclusive patch weights, comparing relative vs independent logits.
    l = torch.logit(p,eps=1e-5)
    if paired:
        cost = F.softplus(1-l+l.flip(0))
    else:
        cost = .5*(F.softplus(-l)+F.softplus(l.flip(0)))
    return ((cost*w).sum(-1)/w.sum(-1).clamp_min(1)).mean()


def load(d,split,i):
    return torch.load(d/'data'/f'{split}-{i}.pt',weights_only=True,map_location='cpu')


def fit(data,out,seed,modes):
    nets,opts = {},{}
    for name in modes:
        torch.manual_seed(seed)
        net = nets[name] = Head(name).cuda()
        opts[name] = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    start = time.monotonic()
    order = np.random.default_rng(seed).permutation(len(data))
    for step,i in enumerate(order):
        x,s,t = [v.cuda() for v in data[i][:3]]
        logits = base(x)
        for name,net in nets.items():
            p,parent = net(x,s[:2],logits)
            loss = seg(p,t[:2])
            if net.aux:
                loss = loss + .25*seg(parent,torch.stack([s[2],t[2]]))
            if name in ('M5','M6','M7'):
                loss = loss + .25*contrast(p,t[:2],name!='M7')
            opt = opts[name]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step%200==0: print(seed,step,round(time.monotonic()-start,2),float(loss),flush=True)
    for name,net in nets.items():
        assert all(torch.isfinite(v).all() for v in net.parameters())
        torch.save(net.state_dict(),out/f'{name}-{seed}.pt')
    print('fit',seed,len(data),time.monotonic()-start,flush=True)
    return nets


@torch.no_grad()
def evaluate(dev,nets,out,seed):
    rows = []
    for i,item in enumerate(dev):
        x,s,t,hit = [v.cuda() for v in item]
        logits = base(x)
        att = logits.softmax(-1).expand(2,-1,-1)
        # P2 and P3 use labels explicitly, and are excluded from model selection.
        pred = dict(P1=read(att,s[:2]),P2=read(att,s[:2],(s[2],torch.ones_like(t[2]))),
                    P3=read(att,s[:2],(s[2],t[2])))
        for name,net in nets.items():
            p = net(x,s[:2],logits)[0]
            if i==0:
                single = torch.cat([net(x,v[None],logits)[0] for v in s[:2]])
                torch.testing.assert_close(p,single,atol=2e-5,rtol=1e-4)
            pred[name]=p
        p = torch.stack(list(pred.values()))
        assert torch.isfinite(p).all()
        ids = p.topk(5,-1).indices
        hits = hit[:2].expand_as(p).gather(-1,ids)
        order = p.argsort(-1,descending=True)
        rel = t[:2].expand_as(p).gather(-1,order)
        precision = rel.cumsum(-1)/torch.arange(1,1370,device=p.device)
        ap = (precision*rel).sum(-1)/rel.sum(-1).clamp_min(1e-6)
        own = (t[:2]-t[:2].flip(0)).relu()
        gap = ((p-p.flip(1))*own).sum(-1)/own.sum(-1).clamp_min(1e-6)
        vals = torch.stack([ap,hits[:,:,0],hits.amax(-1),gap,ids[:,:,0].float()],-1).cpu().tolist()
        rows.append(dict(zip(pred,vals)))
    (out/f'dev-{seed}.json').write_text(json.dumps(rows))
    return rows


if __name__=='__main__':
    d,out = map(Path,sys.argv[1:3])
    torch.set_num_threads(1)
    dev = [load(d,'val',i) for i in range(500)]
    data = [load(d,k,i) for k in ('train','siblings') for i in range(600)]
    print('parameters',sum(v.numel() for v in Head('M1').parameters()))
    for seed in map(int,sys.argv[3:]):
        models = fit(data,out,seed,MODES)
        evaluate(dev,models,out,seed)
        print('dev',seed,'peak',torch.cuda.max_memory_allocated(),flush=True)
