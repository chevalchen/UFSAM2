"""Learn a pre-decode control from D3 only. The policy never sees query IoUs."""
from pathlib import Path
import json, sys, numpy as np, torch
from torch import nn
from report020 import load, mismatches, paired

ARMS=('response','area','semantic','curve','joint')
def describe(x):
    return np.stack([x.mean(1),x.max(1),x.std(1),*(np.mean(x>u,axis=1) for u in (.05,.2,.5,.8))],1)

def features(d,arm,swap=False):
    p=d['p']
    m=describe(p)
    z=np.column_stack([m,describe(p/p.max(1,keepdims=True).clip(1e-6))])
    geo=np.stack([d['area'],d['ps'],d['pq'],d['area']/d['ps'].clip(1e-6)],1)
    geo=np.log(geo.clip(1e-6))
    if arm=='support':
        geo[:,1:]=0
    sem=np.column_stack([describe(d['sem']),describe(p*d['sem']),d['gr']])
    inv=d['support'][:,0]
    if swap: inv=inv[mismatches(d)]
    groups=[z,geo if arm in ('area','joint','support') else geo*0,
            sem if arm in ('semantic','joint') else sem*0,
            inv if arm in ('curve','joint') else inv*0]
    return np.column_stack(groups).astype('float32')

def target(d):
    # Learn best branch-control and quality of the original G7 selection.
    old=d['native'][np.arange(len(d['hit'])),d['score'].argmax(1)]
    return np.column_stack([d['val'][:,0,:,-1],old])

def train(d,arm):
    x=features(d,arm)
    avg=x.mean(0)
    std=x.std(0).clip(1e-4)
    z=torch.tensor((x-avg)/std)
    y=torch.tensor(target(d),dtype=torch.float32)
    torch.manual_seed(0)
    net=nn.Sequential(nn.Linear(z.shape[1],64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,21))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    for _ in range(1200):
        idx=torch.randint(len(z),(64,))
        out=net(z[idx])
        err=out-y[idx]
        loss=err.square().mean()+((err-err.mean(1,True))**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    return net.eval(),avg,std

@torch.no_grad()
def predict(d,model,arm,swap):
    net,avg,std=model
    x=features(d,arm,swap)
    v=net(torch.tensor(((x-avg)/std).clip(-6,6))).numpy()
    assert np.isfinite(v).all()
    single=v[:,:20].argmax(1)
    route=v.argmax(1) # 20 is the pre-existing G7 path
    # One requested level for each of the two prompts, selected by Soft Dice.
    pair=v[:,:20].reshape(-1,2,10).argmax(2)+np.array([0,10])
    q=np.take_along_axis(d['val'][:,0,:,0],pair,axis=1)
    two=pair[np.arange(len(pair)),q.argmax(1)]
    return single,two,route

def evaluate(d,models):
    y=target(d)
    j=np.arange(len(y))
    r={'G7':y[:,20],'O_ten':y[:,:20].max(1)}
    picks={}
    for arm,v in models.items():
        for swap in ([False,True] if arm in ('joint','curve') else [False]):
            for key,idx in zip(('one','two','route'),predict(d,v,arm,swap)):
                k=arm+('_wrong' if swap else '')+'_'+key
                picks[k]=idx
                r[k]=y[j,idx]
    return picks,r

def summary(d,r):
    ans={}
    for name,keep in [('part',d['cat']>=0),('whole',d['cat']==-1),('nonempty_part',(d['cat']>=0)&(d['truth']>0))]:
        if not keep.any():continue
        c=d['cat'][keep]
        ans[name]={k:[float(v[keep].mean()*100),float(100*np.mean([v[keep][c==i].mean() for i in np.unique(c)]))] for k,v in r.items()}
        if name=='part':
            ans['CI']={k:paired((r['joint_two']-r[k])[keep],c,True)
                       for k in ['G7','response_two','area_two','semantic_two','curve_two','joint_wrong_two']}
    if (d['cat']==-1).any():
        whole=d['cat'][::2]==-1
        for key,keep in [('swap',~whole),('whole_part',whole)]:
            ans[key]={k:int((v.reshape(-1,2)[keep]>=.5).all(1).sum()) for k,v in r.items()}
    return ans

def main(o,e,smoke):
    torch.set_num_threads(1)
    if smoke:
        rng=np.random.default_rng(0)
        tr={k:rng.random((8,*shape)).astype('float32') for k,shape in
            dict(p=(1369,),sem=(1369,),area=(),ps=(),pq=(),gr=(),hit=(),truth=(),
                 score=(8,),native=(8,),support=(2,10),val=(2,20,4)).items()}
        tr.update(cat=np.array([-1,1,2,3]*2),src=np.arange(8))
    else:
        tr=load(o/'scan',o/'native','D3')
        assert len(tr['hit'])==2394 and (tr['area']>0).all() and (tr['truth']>0).all()
    models={a:train(tr,a) for a in ARMS}
    if smoke:
        p,r=evaluate(tr,models)
        json.dumps(summary(tr,r),allow_nan=False)
        print('synthetic pipeline check, weights discarded')
        return
    torch.save({k:(v.state_dict(),torch.tensor(a),torch.tensor(b)) for k,(v,a,b) in models.items()},o/'models.pt')
    result={}
    for k in 'ABCH':
        d=load(e/'s1/data',e/'n2/data',k)
        p,r=evaluate(d,models)
        np.savez(o/f'{k}.npz',**p)
        result[k]=summary(d,r)
        print(k,result[k]['part']['G7'],result[k]['part']['joint_two'])
    (o/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),len(sys.argv)>3)
