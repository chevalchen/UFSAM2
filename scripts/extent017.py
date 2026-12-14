"""Learn four box boundaries from axis summaries of the frozen M1 response."""
import json
import sys
from pathlib import Path
from train016 import base, Head, load, F, nn, torch, np


def frozen(root):
    net=Head('M1')
    net.load_state_dict(torch.load(root/'r1/M1-0.pt',map_location='cpu',weights_only=True))
    return net.cuda().eval().requires_grad_(False)


def profiles(x):
    x=x.reshape(-1,37,37)
    axes=torch.stack((x.transpose(1,2),x),1)
    peak=x.amax((1,2),keepdim=True).clamp_min(1e-6)
    r=axes/peak[...,None]
    return torch.stack([axes.mean(-1),axes.amax(-1),r.mean(-1),r.amax(-1),
                        r.square().mean(-1),(r>.45).float().mean(-1)],2)


def bounds(y):
    coords=torch.arange(37,device=y.device)
    projected=profiles(y)[:,:,1]>0
    left=torch.where(projected,coords,36).amin(-1)
    right=torch.where(projected,coords,0).amax(-1)
    return torch.stack((left,right),-1)


class Extent(nn.Module):
    def __init__(self,support):
        super().__init__()
        self.support=support
        self.conv=nn.Sequential(nn.Conv1d(13,32,3,padding=1),nn.GELU(),
            nn.Conv1d(32,32,5,dilation=2,padding=4),nn.GELU(),
            nn.Conv1d(32,32,5,dilation=4,padding=8),nn.GELU(),
            nn.Conv1d(32,2,3,padding=1))

    def forward(self,p,s):
        q=profiles(p)
        context=profiles(s) if self.support else q
        pos=torch.linspace(-1,1,37,device=p.device).expand(len(p),2,1,37)
        return self.conv(torch.cat([q,context,pos],2).flatten(0,1)).reshape(-1,2,2,37)


def rectangle(lr):
    return torch.cat([lr.amin(-1),lr.amax(-1)+1],-1).float()*14


def models(out=None):
    nets={}
    for key in ('query','support'):
        torch.manual_seed(0)
        net=Extent(key=='support').cuda()
        if out is not None:
            net.load_state_dict(torch.load(out/f'{key}.pt',map_location='cpu',weights_only=True))
            net.eval()
        nets[key]=net
    return nets


def train(root,out):
    head=frozen(root)
    nets=models()
    opts={k:torch.optim.AdamW(v.parameters(),lr=.001,weight_decay=.01) for k,v in nets.items()}
    records=[]
    for split in ('train','siblings'):
        for i in range(600):
            x,s,t,_=load(root/'cache1',split,i)
            x,s=x.cuda(),s[:2].cuda()
            p=head(x,s,base(x))[0]
            records.append((p,s,t[:2].cuda()))
            if i%200==0: print(split,i,flush=True)
    rng=np.random.default_rng(0)
    stats={}
    for epoch in range(8):
        losses={k:[] for k in nets}
        for batch in rng.permutation(len(records)).reshape(-1,8):
            p,s,t=[torch.cat(a) for a in zip(*(records[i] for i in batch))]
            valid=t.sum(-1)>0
            y=bounds(t[valid])
            for k,net in nets.items():
                scores=net(p[valid],s[valid])
                loss=F.cross_entropy(scores.reshape(-1,37),y.flatten())
                opts[k].zero_grad(set_to_none=True)
                loss.backward()
                opts[k].step()
                losses[k].append(float(loss))
        stats[epoch]={k:float(np.mean(v)) for k,v in losses.items()}
        print(epoch,stats[epoch],flush=True)
    for k,net in nets.items():
        assert all(torch.isfinite(p).all() for p in net.parameters())
        torch.save(net.state_dict(),out/f'{k}.pt')
    (out/'training.json').write_text(json.dumps(stats))
    print('parameters',sum(p.numel() for p in nets['query'].parameters()))


if __name__=='__main__':
    train(*map(Path,sys.argv[1:3]))
