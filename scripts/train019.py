"""Seed-0 controlled matching heads, same task order as EXP-018."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train016 import base, read, seg, load, Head
from train018 import ROOT, CACHE, example, build

PREV = ROOT/'exp018_artifacts'
BANK = PREV/'a1'


class Match(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.f, config = map(int,key[1:].split('_'))
        self.scale = ((1/.07,8,1/.035) if self.f<=3 else (8,4,1/.07))[config]
        linear = nn.Linear(1024,64,bias=False)
        if self.f==2:
            self.embed = nn.Sequential(linear,nn.GELU(),nn.Linear(64,64),nn.LayerNorm(64))
        elif self.f==3:
            self.embed = nn.Sequential(nn.Linear(1024,34),nn.GELU(),nn.Linear(34,1024))
        elif self.f:
            self.embed = nn.Sequential(linear,nn.LayerNorm(64))
        if self.f==5:
            self.w = nn.Parameter(torch.zeros(64))
        if self.f in (6,7):
            self.gate = nn.Linear(64,64)

    def forward(self,x,m,logits,override=None):
        if not self.f:
            return read(logits[None].softmax(-1),m)
        z = self.embed(x)
        s,q = F.normalize(z+x if self.f==3 else z,dim=-1)
        metric = 1.
        if self.f==5:
            metric = 1+.9*self.w.tanh()
        if self.f in (6,7):
            w = torch.ones_like(m)
            proto = (w @ z[0])/w.sum(-1,keepdim=True)
            if self.f==7:
                proto = torch.ones_like(proto)
            metric = 1+.9*self.gate(proto).tanh() if override is None else override
            self.last = metric.detach()
            metric = metric[:,None]
        delta = (q[None]*metric) @ s.T
        v = self.scale*delta
        if self.f>=4:
            v = logits[None]+v
        return read(v.softmax(-1),m)


def init(key):
    torch.manual_seed(0)
    return Match(key).cuda()


def prior(arm):
    return torch.load(PREV/f't1/{arm}-0.pt',map_location='cuda',weights_only=True)


def restore(out,arm,key):
    net = init(key)
    if key=='F6_0':
        state = {k:v for k,v in prior(arm).items() if not k.startswith('parent.')}
    elif key=='F0_0':
        return net.eval()
    else:
        state = torch.load(out/f'{arm}-{key}.pt',map_location='cuda',weights_only=True)
    net.load_state_dict(state)
    return net.eval()


def fit(out,arm,keys):
    ds = json.loads((BANK/f'{arm}.json').read_text())
    order = np.random.default_rng(0).permutation(len(ds['rows'])).reshape(1200,-1)
    model = build() if arm!='D0' else None
    hashes = {p:h for h,p in (l.split() for l in (CACHE/'data.sha256').read_text().splitlines())}
    nets = {k:init(k) for k in keys}
    opts = {k:torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01) for k,net in nets.items()}
    start = time.monotonic()
    losses = torch.zeros(len(keys),device='cuda')
    for step,indices in enumerate(order):
        tasks = []
        for i in indices:
            if arm=='D0':
                split = 'train' if i<600 else 'siblings'
                path = f'data/{split}-{i%600}.pt'
                assert hashlib.sha256((CACHE/path).read_bytes()).hexdigest()==hashes[path]
                x,s,t,_ = load(CACHE,split,i%600)
                x,s,t = x.cuda(),s[:2].cuda(),t[:2].cuda()
            else:
                x,s,y = example(model,ds['parents'],ds['rows'][i])
                model.clear()
                t = F.adaptive_avg_pool2d(y[:,None],37).flatten(1)
            tasks.append((x,s,t,base(x)))
        for j,(k,net) in enumerate(nets.items()):
            opt = opts[k]
            opt.zero_grad(set_to_none=True)
            loss = sum(seg(net(x,s,l),t) for x,s,t,l in tasks)/len(tasks)
            loss.backward()
            opt.step()
            losses[j] += loss.detach()
        if step%200==0 or step==1199:
            assert torch.isfinite(losses).all()
            print(arm,keys,step,round(time.monotonic()-start,1),(losses/(step+1)).tolist())
    stats = {}
    for k,net in nets.items():
        assert all(p.grad is not None and torch.isfinite(p).all() for p in net.parameters())
        stats[k] = sum(p.numel() for p in net.parameters())
        if k=='F6_0':
            ref = prior(arm)
            err = max(float((v-ref[n]).abs().max()) for n,v in net.state_dict().items())
            print('replay error',arm,err)
            assert err<1e-5
        torch.save(net.state_dict(),out/f'{arm}-{k}.pt')
    print(stats)


if __name__=='__main__':
    torch.set_num_threads(1)
    out = Path(sys.argv[1])
    i = int(sys.argv[2])
    if i<6:
        keys = [f'F{i+1}_{j}' for j in range(3)]
        if i==5:
            keys.append('F7_0')
        fit(out,'D0',keys)
    else:
        fit(out,f'D{i-4}',[f'F{f}_{j}' for f in range(1,4) for j in range(3)]+['F6_0'])
