"""EXP-020 V2. All control choices learned/locked on D3. Query IoUs for reporting only."""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from report020 import load,mismatches,paired
from learn020 import features,ARMS,predict

E=Path('/data6/chensq/UFSAM2/exp020_artifacts')
T=E/'t1'
ROOT=Path(sys.argv[1])
TEST='ABCH'

def prepare():
    for k in ['D3',*TEST]:
        print('reading',k,flush=True)
        d=load(T/'scan',T/'native',k) if k=='D3' else load(E/'s1/data',E/'n2/data',k)
        assert len(d['hit'])==dict(D3=2394,A=1000,B=2000,C=2000,H=400)[k]
        np.savez(ROOT/f'{k}.npz',**d)
    (ROOT/'cached').touch()

def read(k):
    return dict(np.load(ROOT/f'{k}.npz',allow_pickle=False))

def grid(kind):
    l,r=np.indices((10,10)).reshape(2,-1)
    if kind=='dd':
        keep=l<r
        return l[keep]+10,r[keep]+10
    return l,r+10

def choose(scores,l,r):
    return np.where(scores[:,l]>=scores[:,r],l,r)

def take(v,i):
    return v[np.arange(len(v)),i]

def native(d):
    return take(d['native'],d['score'].argmax(1))

def fixed(tr,d,t):
    a=tr['val'][:,t]
    b=d['val'][:,t]
    result={}
    for kind in ('mix','dd'):
        l,r=grid(kind)
        ix=choose(a[:,:,0],l,r)
        u=np.take_along_axis(a[:,:,3],ix,axis=1).mean(0)
        opts={kind:int(u.argmax())}
        if kind=='mix':
            opts['shared']=int(np.where(l==r-10,u,-1).argmax())
            opts['dense']=None
            opts['point']=None
        for name,c in opts.items():
            if c is not None:
                left,right=l[c],r[c]
            else:
                start=10 if name=='dense' else 0
                left=right=start+a[:,start:start+10,3].mean(0).argmax()
            result[name]=(int(left),int(right),choose(b[:,:,0],left,right))
    return result

def feats(d,arm,swap=None):
    x=features(d,'joint')
    # 14 M1 statistics, 4 geometric, 15 semantic, 10 support inversion
    assert x.shape[1]==43
    if swap is not None:
        x[:,14:]=x[swap,14:]
    if arm=='constant':return x*0
    if arm=='support':
        x[:,15:]=0
        return x
    if arm in ('joint','protect'):return x
    return features(d,arm)

def fit(d,arm,kind,device):
    x=feats(d,arm)
    mu=x.mean(0)
    sd=x.std(0).clip(1e-4)
    z=torch.as_tensor((x-mu)/sd,device=device)
    scores=d['val'][:,0,:,0]
    y=d['val'][:,0,:,3]
    ix=choose(scores,*grid(kind))
    u=np.take_along_axis(y,ix,axis=1)
    if arm=='protect':
        u=u-.5*((native(d)[:,None]>=.5)&(u<.5))
    u=torch.as_tensor(u,dtype=torch.float32,device=device)
    torch.manual_seed(0)
    net=nn.Sequential(nn.Linear(43,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,u.shape[1])).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(0)
    batches=torch.as_tensor(rng.integers(len(z),size=(1200,64)),device=device)
    for idx in batches:
        err=net(z[idx])-u[idx]
        loss=err.square().mean()+(err-err.mean(1,True)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    return net.cpu().eval(),mu,sd

@torch.no_grad()
def policy(d,model,arm,kind,swap=None):
    net,mu,sd=model
    x=((feats(d,arm,swap)-mu)/sd).clip(-6,6)
    v=net(torch.from_numpy(x)).numpy()
    assert np.isfinite(v).all()
    j=v.argmax(1)
    l,r=grid(kind)
    scores=d['val'][:,0,:,0]
    pick=np.where(take(scores,l[j])>=take(scores,r[j]),l[j],r[j])
    assert pick.shape==(len(scores),)
    all_picks=choose(scores,l,r)
    np.testing.assert_array_equal(pick,take(all_picks,j))
    return pick,j

def summarize(d,v):
    cat=d['cat']
    out={}
    part=cat!=-1
    cls,c=np.unique(cat[part],return_inverse=True)
    old=v['G7']>=.5
    for k,z in v.items():
        good=z>=.5
        row=dict(macro=float(100*np.mean(np.bincount(c,weights=z[part])/np.bincount(c))),
                 mean=float(100*z[part].mean()))
        if (~part).any():
            row['whole']=float(z[~part].mean()*100)
            for name,ix in [('swap',part[::2]),('wp',~part[::2])]:
                a=old.reshape(-1,2)[ix].all(1)
                b=good.reshape(-1,2)[ix].all(1)
                row[name]=[int(b.sum()),int((~a&b).sum()),int((a&~b).sum())]
        out[k]=row
    ci={}
    for k in ['T1_area','T1_response','T1_curve','mix_response','mix_support','mix_area','mix_joint','mix_protect','dd_area','fixed_mix']:
        ci[k]={b:paired((v[k]-v[b])[part],cat[part],True) for b in ['fixed_mix','G7','T1_area','mix_response','mix_area','mix_joint_wrong']}
    return dict(metrics=out,interval=ci)

def replay_models():
    bank=torch.load(T/'models.pt',map_location='cpu',weights_only=True)
    result={}
    for arm,(state,avg,std) in bank.items():
        net=nn.Sequential(nn.Linear(43,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,21))
        net.load_state_dict(state)
        result[arm]=(net.eval(),avg.numpy(),std.numpy())
    return result

def run(resume=False):
    torch.set_num_threads(1)
    train=read('D3')
    prior=replay_models()
    models={}
    # Small cached matrices fit in RAM. Leave the shared GPU free for segmentation.
    saved=torch.load(ROOT/'weights.pt',map_location='cpu',weights_only=True) if resume else None
    for kind in ('mix','dd'):
        for arm in ['constant','response','support','area','semantic','curve','joint','protect']:
            if resume:
                state,mu,sd=saved[kind,arm]
                net=nn.Sequential(nn.Linear(43,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,len(grid(kind)[0])))
                net.load_state_dict(state)
                models[kind,arm]=(net.eval(),mu.numpy(),sd.numpy())
            else:
                print('fit',kind,arm,flush=True)
                models[kind,arm]=fit(train,arm,kind,'cpu')
    if not resume:
        torch.save({k:(a.state_dict(),torch.tensor(b),torch.tensor(c)) for k,(a,b,c) in models.items()},ROOT/'weights.pt')
    results={}
    for split in TEST:
        print('evaluate',split,flush=True)
        d=read(split)
        res={'G7':native(d)}
        ids={}
        configs={}
        y=d['val'][:,0,:,3]
        for t in (0,1):
            for name,(a,b,i) in fixed(train,d,t).items():
                tag=('fixed_' if t==0 else 'thr0_')+name
                configs[tag]=[a,b]
                res[tag]=take(d['val'][:,t,:,3],i)
        with np.load(T/f'{split}.npz') as old:
            for arm in ARMS:
                model=prior[arm]
                _,pick,_=predict(d,model,arm,False)
                np.testing.assert_array_equal(old[arm+'_two'],pick)
                res['T1_'+arm]=take(y,pick)
                net,mu,sd=model
                x=((features(d,arm)-mu)/sd).clip(-6,6)
                q=net(torch.from_numpy(x)).detach().numpy()
                res['dense_'+arm]=take(y,q[:,10:20].argmax(1)+10)
                res['T1_'+arm+'_wrong']=take(y,old[arm+'_wrong_two']) if arm in ('joint','curve') else res['T1_'+arm]
                if arm not in ('joint','curve'): del res['T1_'+arm+'_wrong']
        wrong=mismatches(d)
        for (kind,arm),model in models.items():
            variants={'':None}
            if arm=='joint':
                variants['_wrong']=wrong
                if split in 'AB': variants['_flip']=np.arange(len(wrong))^1
            for suffix,swap in variants.items():
                key=kind+'_'+arm+suffix
                pick,comb=policy(d,model,arm,kind,swap)
                ids[key]=np.stack([pick,comb])
                res[key]=take(y,pick)
        np.savez(ROOT/f'picks-{split}.npz',**ids)
        results[split]=summarize(d,res)
        results[split]['fixed']=configs
        print(split,configs,{k:round(v['macro'],3) for k,v in results[split]['metrics'].items()})
    (ROOT/'results.json').write_text(json.dumps(results,indent=1,allow_nan=False))

if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[2]=='prepare':prepare()
    else:run(sys.argv[2]=='resume')
