"""One frozen single-mask replay per prompt. Labels stay outside predict()."""
import json,sys,time
from unittest.mock import patch
from pathlib import Path
import run_exp014 as base
from exp014_b2 import Trace,grid,score,now,ROOT,torch,np,F

ART=ROOT.parent/'exp014_artifacts'
STEPS=ROOT/'ordinary_paired_v1/paired-steps.json'


def datasets():
    tr,va=[json.loads((ROOT/f'pilot_v1/{s}.json').read_text()) for s in ('train','val')]
    pairs=json.loads(STEPS.read_text())
    assert len(pairs)==600 and all(a==b and a[2]==-1 for a,b in pairs)
    tr['pairs']=[a for a,b in pairs]
    assert not images(tr)&images(va)
    return va,tr


def images(ds):
    return {ds['parents'][str(k)]['image'] for p in ds['pairs'] for k in p[:2]}


def build():
    np.random.seed(0)
    torch.manual_seed(0)
    with patch.object(base,'Probe',Trace):
        return base.build()


def predict(model,s,q,mask,features=None):
    torch.cuda.reset_peak_memory_stats()
    t=now()
    model.trace={'used':[]}
    model.set_reference(s[None,None],mask.clone()[None,None])
    model.set_target(q[None])
    if features is None:
        features=model.extract_img_feats()
    quality=[]
    orig=model.predictor.predict_torch
    def collect(*a,**kw):
        out=orig(*a,**kw)
        quality.append(out[1][:,0])
        return out
    with patch.object(model,'extract_img_feats',lambda:features),patch.object(model.predictor,'predict_torch',collect):
        pred,(xy,_)=model.predict()
    seconds=now()-t
    used=model.trace['used']
    m=grid(torch.cat(model.parts))[:,0] if model.parts else pred.bool()[:0,:518,:518]
    u=grid(pred[None])[0,0]
    assert torch.equal(u,m[used].any(0))
    model.parts=[]
    model.clear()
    item=dict(xy=xy.astype(int),used=np.array(used,int),quality=torch.cat(quality).cpu().numpy() if quality else np.empty(0),
              masks=np.packbits(m.cpu().numpy(),axis=0),support=F.adaptive_avg_pool2d(mask[None,None],37)[0,0].cpu().numpy(),
              seconds=seconds,peak=torch.cuda.max_memory_allocated())
    return item,features,pred


@torch.inference_mode()
def main(out,mode):
    ds=datasets()
    old={(r['i'],r['slot']):r for p in (ART/'b2').glob('[01].jsonl') for r in map(json.loads,p.open())}
    model=build()
    for split,data in zip(('val','train'),ds):
        for i,(s,q,a,b) in enumerate(data['pairs']):
            if mode=='smoke':
                if split!='val' or i not in (0,1,4,5): continue
            elif i%2!=int(mode): continue
            dest=out/f'{split}-{i}.npz'
            if dest.exists(): continue
            ref,src=base.frame(data['parents'][str(s)],(a,b),1024)
            query,(u,v,parent)=base.frame(data['parents'][str(q)],(a,b,-1),518)
            features=None
            result=dict(parent=parent.bool().cpu().numpy())
            for j,target in enumerate((u,v)):
                item,features,pred=predict(model,ref.cuda(),query.cuda(),src[j],features)
                iou=float(score(grid(pred[None])[0,0],target.bool()))
                if split=='val':
                    r=old[i,j]
                    assert item['xy'].tolist()==r['xy'] and item['used'].tolist()==r['trace']['used'] and iou==r['single']['iou'],(i,j)
                item.update(gt=target.bool().cpu().numpy(),iou=iou)
                result.update({str(j)+k:x for k,x in item.items()})
            result['features']=torch.cat(features).cpu().numpy()
            np.savez(dest.with_suffix('.tmp.npz'),**result)
            dest.with_suffix('.tmp.npz').rename(dest)
            print(split,i,now(),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
