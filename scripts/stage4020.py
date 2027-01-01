"""EXP-020 stage four. Frozen D3 seed 0. No benchmark labels in any policy."""
from pathlib import Path
import json, sys, time
import numpy as np
import torch
from torch import nn
from full020 import E,H,build,restore,inputs,native,controlled,counts,JOBS,ref,summarize
from learn020 import features,train

PREV=E/'full3'
TAGS=['G7','Fixed','Response','Support','Area','SwapArea','SwapSupport','Wider','Fallback']
CONTRASTS=[(t,'Fixed') for t in ('Response','Support','Area','Wider')]+[
    ('Support','Response'),('Area','Support'),('Area','SwapArea'),
    ('Support','SwapSupport'),('Wider','Support'),('Fallback','Support')]
P=E/'t1/models.pt'

def fit(out):
    d=dict(np.load(E/'v2b/D3.npz'))
    assert len(d['area'])==2394 and (d['area']>0).all()
    old=torch.load(P,map_location='cpu',weights_only=True)
    # Verify replay using an existing arm before applying the same recipe to Support.
    for arm in ('response','support'):
        net,avg,std=train(d,arm)
        if arm=='response':
            for name,w in net.state_dict().items():
                torch.testing.assert_close(w,old[arm][0][name])
        else:
            torch.save((net.state_dict(),torch.tensor(avg),torch.tensor(std)),out/'support.pt')
    v=d['val'][:,0]
    l,r=np.indices((10,10)).reshape(2,-1)
    r+=10
    idx=np.where(v[:,l,0]>=v[:,r,0],l,r)
    opt=np.take_along_axis(v[:,:,3],idx,axis=1).mean(0).argmax()
    assert (l[opt],r[opt])==(7,15)
    limit=float(np.quantile(d['area']*d['p'].mean(1),.90))
    print('D3 locked',len(d['area']),limit)
    (out/'limit.json').write_text(json.dumps(limit))

def models(root):
    saved=torch.load(P,map_location='cpu',weights_only=True)
    saved['support']=torch.load(root/'support.pt',map_location='cpu',weights_only=True)
    nets={}
    for k in ('area','support','response'):
        net=nn.Sequential(nn.Linear(43,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,21))
        sd,m,s=saved[k]
        net.load_state_dict(sd)
        nets[k]=(net.eval(),m,s)
    return nets,json.loads((root/'limit.json').read_text())

def choose(nets,p,geo,other,limit):
    def vector(g):
        a,s,q=g
        d=dict(p=p[None],area=np.array([a]),ps=np.array([s]),pq=np.array([q]),
               sem=np.zeros((1,1369),np.float32),gr=np.zeros(1),support=np.zeros((1,2,10)))
        return torch.from_numpy(features(d,'area'))
    x=vector(geo)
    wrong=vector([other[0],other[1],geo[2]])
    def pair(k,z):
        net,m,s=nets[k]
        z=z.clone()
        if k=='support':z[:,15:]=0
        if k=='response':z[:,14:]=0
        v=net(((z-m)/s).clip(-6,6))[0]
        assert torch.isfinite(v).all()
        return [v[:10].argmax().item(),10+v[10:20].argmax().item()]
    b=pair('support',x)
    gate=bool(geo[0]*p.mean()>limit)
    wider=[min(b[0]+1,9),min(b[1]+1,19)] if gate else b
    return [[7,15],pair('response',x),b,pair('area',x),pair('area',wrong),
            pair('support',wrong),wider],gate

def donors(maps):
    # Random derangement inside blocks ordered by M1 mass, without class labels.
    rng=np.random.default_rng(0)
    donor=np.arange(len(maps))
    for group in np.array_split(np.argsort(maps.mean(1),kind='stable'),max(1,len(maps)//32)):
        a=rng.permutation(group)
        donor[a]=np.roll(a,1)
    assert (donor!=np.arange(len(maps))).all()
    return donor

@torch.inference_mode()
def run(out,stage,smoke):
    if stage=='native':
        model=build()
        heads=[restore(H.parent/'t1','D3',k) for k in ('F6_0','F1_0')]
    else:
        from scan020 import build_sam2,SAM2ImagePredictor,U
        pr=SAM2ImagePredictor(build_sam2('configs/unsamv2_small.yaml',str(U),apply_postprocessing=False).eval(),mask_threshold=-1)
        nets,limit=models(out.parent if smoke else out)
    for key in ([JOBS[0],JOBS[4],'pin00','fss:0'] if smoke else JOBS):
        try:(out/f'{stage}-{key}.claim').touch(exist_ok=False)
        except FileExistsError:continue
        print(stage,key)
        _,expected,old,it=inputs(key)
        length=2 if smoke else len(expected)
        with np.load(PREV/(key+'.npz')) as z:
            maps,pos,pairs=[z[k][:length] for k in ('p','pos','pairs')]
        assert len(maps)==length
        path=out/(key+'.partial')
        cache=out/(key+'.npz')
        if stage=='native':geometry=[]
        else:
            geometry=np.load(cache)['geo']
            donor=donors(maps)
            assert geometry.shape==(length,3)
        start=time.monotonic()
        with (PREV/(key+'.jsonl')).open() as hist,path.open('x') as f:
            for n,(i,ids,y,q,s,m,_) in enumerate(it):
                idx,c,d,sel=json.loads(next(hist))
                assert i==idx==expected[n]==old[i]['i'] and old[i]['ids']==ids and c==ids['class_id']
                if stage=='native':
                    h,pick,p,pts,g=native(model,heads,None,q,s,m,y.shape[-2:])
                    assert pick==sel[0] and counts({'G7':h},y.cuda())['G7']==d['G7']
                    assert np.array_equal(p,maps[n]) and pts==pos[n].tolist()
                    geometry.append(g)
                else:
                    req,gate=choose(nets,maps[n],geometry[n],geometry[donor[n]],limit)
                    assert req[3]==pairs[n,0].tolist(),(key,i,'area pair')
                    masks,picks=controlled(pr,q,torch.tensor(maps[n][None],device='cuda'),pos[n].tolist(),
                                           req,y.shape[-2:],TAGS[1:-1])
                    scores=counts(masks,y.cuda())
                    assert picks[3]==sel[1] and scores['Area']==d['T1_Area'],(key,i,'area replay')
                    if n==0:
                        for k,v in masks.items():
                            assert scores[k]==[a.tolist() for a in ref.Evaluator.classify_prediction(v,{'query_mask':y.cuda()},device='cuda')]
                    scores['Fallback']=d['G7'] if gate else scores['Support']
                    selected=[sel[0],*picks,sel[0] if gate else picks[2]]
                    print(json.dumps([i,c,dict(G7=d['G7'],**scores),selected]),file=f)
                    if n==0:diag=[]
                    diag.append([int(donor[n]),int(gate),*sum(req,[])])
                if n%100==0:print(key,n+1,round(time.monotonic()-start,1),flush=True)
                if smoke and n==1:
                    it.close()
                    break
            assert n+1==length
        if stage=='native':
            np.savez(cache,geo=np.asarray(geometry,np.float32))
            path.rename(out/(key+'.native'))
        else:
            np.save(out/(key+'.npy'),diag)
            path.with_suffix('.meta').write_text(json.dumps(dict(n=length,sha=ref.sha(path))))
            path.rename(path.with_suffix('.jsonl'))

if __name__=='__main__':
    torch.set_num_threads(1)
    out,stage=Path(sys.argv[1]),sys.argv[2]
    if stage=='fit':fit(out)
    elif stage=='report':
        summarize(out,TAGS,CONTRASTS)
        data=json.loads((out/'summary.json').read_text())
        prev=json.loads((PREV/'summary.json').read_text())
        for ds,r in data.items():
            for now,old in [('G7','G7'),('Area','T1_Area')]:
                assert abs(r['miou'][now]-prev[ds]['miou'][old])<1e-8
            keys=[k for k in JOBS if k.startswith('pin' if ds=='partimagenet' else ds+':')]
            a=np.concatenate([np.load(out/(k+'.npy')) for k in keys])
            assert len(a)==r['n']
            r['gated']=int(a[:,1].sum())
        (out/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    else:run(out,stage,sys.argv[3]=='smoke')
