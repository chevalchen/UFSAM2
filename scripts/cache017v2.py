"""Materialize automatic candidates, isolating query labels from the generators."""
import json
import sys
import time
from pathlib import Path
from scope017 import (gf, torch, F, np, build, frozen, models, generate, four, rank,
                      chains, load, base, datasets)


def records(out, split, worker, workers):
    if split=='spin':
        for i,x,s,q,y,_ in chains(out,worker,workers):
            yield i,x,s,q,y
        return
    old=out.parent.parent/'exp016_artifacts/cache1'
    val,train=datasets()
    ds=val if split=='val' else train
    pairs=json.loads((old/'inputs.json').read_text())['pairs'][split]
    for i in range(worker,len(pairs),workers):
        _,q,a,b=pairs[i]
        query,gt=gf.frame(ds['parents'][str(q)],(a,b),518)
        x,s,t,_=load(old,split,i)
        y=torch.stack(gt)
        torch.testing.assert_close(F.adaptive_avg_pool2d(y[:,None],37).flatten(1).cpu(),t[:2])
        yield i,x.cuda(),s[:2].cuda(),query,y


def candidates(net,nets,model,x,s,box):
    p=net(x,s,base(x))[0]
    pos,main,auto=generate(model,nets,p,s)
    if box:
        main.append(four(model.predictor,auto[1].reshape(-1,2,2),None))
    m=torch.cat(main,1)
    return p,m,rank(m,p)[0],pos[:,0]


def check(path,m,y,value,peak):
    ids=list(range(16))+list(range(20,24))
    with np.load(path) as d:
        inter=m.flatten(2).float() @ y.flatten(1).float().T
        a=m.sum((-2,-1))
        iou=(inter/(a[:,:,None]+y.sum((-2,-1))-inter).clamp_min(1)).cpu().numpy()
        prev=d['iou'][:,ids]
        np.testing.assert_array_equal(peak.cpu(),d['peak'])
        np.testing.assert_array_equal(y.sum((-2,-1)).cpu(),d['gt'])
        np.testing.assert_allclose(iou,prev,atol=.003)
        score=value.cpu().numpy()
        np.testing.assert_allclose(score,d['rank'][:,ids],atol=.003)
        for pool in (list(range(16)), list(range(8))+list(range(16,20))+list(range(12,16))):
            ref=d['rank'][:,ids][:,pool].argmax(1)
            np.testing.assert_array_equal(score[:,pool].argmax(1),ref)
            for v,w in zip(iou[:,pool],prev[:,pool]):
                np.testing.assert_array_equal(v.max(0)>=.5,w.max(0)>=.5)
        return np.array([np.abs(iou-prev).max(),np.abs(score-d['rank'][:,ids]).max()])


@torch.inference_mode()
def run(out,worker,workers):
    root=out.parent
    old=root.parent/'exp016_artifacts'
    net,nets,model=frozen(old),models(root/'t1'),build()
    start=time.monotonic()
    for split in ('val','spin','train','siblings'):
        val=split in ('val','spin')
        worst=np.zeros(2)
        for i,x,s,q,y in records(out,split,worker,workers):
            extra={}
            if split=='spin':
                model.set_reference(x[None,None].cuda(),s[0].clone()[None,None])
                model.set_target(q.cuda()[None])
                x=F.normalize(torch.cat(model.extract_img_feats()).float(),dim=-1)
                s=F.adaptive_avg_pool2d(s[:,None],37).flatten(1)
                extra=dict(x=x.cpu().numpy(),s=s.cpu().numpy())
            else:
                model.set_target(q.cuda()[None])
            model.extract_sam_feats()
            p,m,value,peak=candidates(net,nets,model,x,s,val)
            if val:
                key='paco' if split=='val' else 'spin'
                worst=np.maximum(worst,check(root/f'd1/{key}-{i}.npz',m,y,value,peak))
            np.savez(out/f'{split}-{i}.npz',p=p.cpu().numpy(),score=value.cpu().numpy(),
                     masks=np.packbits(m.cpu().numpy(),axis=-1),gt=np.packbits(y.bool().cpu().numpy(),axis=-1),**extra)
            model.clear()
            if i//workers%25==0:
                print(split,i,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
        print(split,'checked',worst,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
