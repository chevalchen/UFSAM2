"""Matched M1 Mix vs single-boundary prompts. No query GT in automatic boxes."""
import hashlib,json,sys,time
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from exp016v2 import decode,plan,rank,base,build,torch,np,F,grid
from extent017 import models,rectangle,bounds,frozen
from cache015 import datasets,base as gf
from spin017 import chains
from train016 import load


def four(predictor,coords,labels):
    x=coords.float()*1024/518
    return torch.cat([grid(predictor._predict(None if labels is None else x,labels,boxes=x if labels is None else None,multimask_output=mode,
                          return_logits=False)[0]) for mode in (False,True)],1)


def exact(y):
    corners=[]
    points=[]
    for a in y.cpu().numpy():
        j,i=np.where(a)
        if not len(j):
            corners.append([0,0,1,1])
            points.append([0,0])
            continue
        corners.append([i.min(),j.min(),i.max()+1,j.max()+1])
        d=distance_transform_edt(np.pad(a,1))[1:-1,1:-1]
        yy,xx=np.unravel_index(d.argmax(),a.shape)
        points.append([xx,yy])
    return torch.tensor(corners,device=y.device),torch.tensor(points,device=y.device)


def generate(model,nets,p,s):
    pos,neg,dense,rel,_=plan(p,torch.ones_like(p))
    predictor=model.predictor
    primary=[decode(predictor,pos[:,:1],[1]),decode(predictor,pos[:,:3],[1,1,1]),
             decode(predictor,torch.cat([pos[:,:1],neg],1),[1,0,0]),
             decode(predictor,pos[:,:1],[1],dense)]
    boxes=[rectangle(bounds((rel>=.45).float()))]
    boxes += [rectangle(net(p,s).argmax(-1)) for net in nets.values()]
    return pos,primary,torch.stack(boxes)


def evaluate(model,nets,p,s,y,other):
    n=len(s)
    pos,main,auto=generate(model,nets,p,s)
    # Diagnostics below use query labels, never feed their predictions into automatic pools.
    gt,click=exact(y)
    boxes=torch.cat([auto,gt[None]],0)
    xy=boxes.reshape(-1,2,2)
    labels=None
    boxed=four(model.predictor,xy,labels).reshape(4,n,4,518,518)
    point=four(model.predictor,click[:,None],torch.ones_like(click[:,:1],dtype=torch.int))
    m=torch.cat(main+list(boxed)+[point],1)
    value,_=rank(m,p)
    xx=torch.arange(518,device=y.device)
    def axis(j):
        return (xx>=boxes[:,:,j,None])&(xx<boxes[:,:,j+2,None])
    raw=(axis(1)[:,:,:,None]&axis(0)[:,:,None,:]).transpose(0,1)
    # Additional raw rectangles have no selection score.
    allm=torch.cat([m,raw],1)
    labels_y=y if not len(other) else torch.cat([y,torch.as_tensor(np.stack(other),device=y.device)])
    mat=allm.flatten(2).float() @ labels_y.flatten(1).float().T
    area=allm.sum((-1,-2))
    size=labels_y.sum((-1,-2))
    ious=mat/(area[:,:,None]+size-mat).clamp_min(1)
    flat=pos[:,0]
    hit=y[torch.arange(n,device=y.device),flat//37*14+7,flat%37*14+7]
    alt=ious[:,:,n:].amax(-1) if len(other) else torch.zeros_like(area)
    return dict(iou=ious[:,:,:n].cpu().numpy(),rank=value.cpu().numpy(),other=alt.cpu().numpy(),
                area=area.cpu().numpy(),gt=size[:n].cpu().numpy(),hit=hit.cpu().numpy(),
                peak=flat.cpu().numpy(),boxes=boxes.cpu().numpy())


def paco(old):
    ds=datasets()[0]
    keys={p:h for h,p in (l.split() for l in (old/'cache1/data.sha256').read_text().splitlines())}
    for i,(_,q,a,b) in enumerate(ds['pairs']):
        query,target=gf.frame(ds['parents'][str(q)],(a,b,-1),518)
        f=f'data/val-{i}.pt'
        assert hashlib.sha256((old/'cache1'/f).read_bytes()).hexdigest()==keys[f]
        x,s,_,_=load(old/'cache1','val',i)
        yield i,x.cuda(),s[:2].cuda(),query,torch.stack(target),a!=-1


@torch.inference_mode()
def run(out,mode):
    root=out.parent
    old=root.parent/'exp016_artifacts'
    head=frozen(old)
    model=build()
    nets=models(root/'t1')
    start=time.monotonic()
    stream=paco(old) if mode=='paco' else chains(out)
    dev=json.loads((old/'r1/dev-0.json').read_text())
    for i,x,s,q,y,ex in stream:
        if mode=='spin':
            model.set_reference(x[None,None].cuda(),s[0].clone()[None,None])
            model.set_target(q.cuda()[None])
            x=F.normalize(torch.cat(model.extract_img_feats()).float(),dim=-1)
            s=F.adaptive_avg_pool2d(s[:,None],37).flatten(1)
        else:
            model.set_target(q.cuda()[None])
        model.extract_sam_feats()
        p=head(x,s,base(x))[0]
        if i==0:
            for j in range(len(s)):
                single=head(x,s[j:j+1],base(x))[0]
                torch.testing.assert_close(single,p[j:j+1],atol=2e-5,rtol=1e-4)
        res=evaluate(model,nets,p,s,y[:len(s)],ex if mode=='spin' else [y[2].cpu().numpy()])
        if mode=='paco':
            res['parts']=ex
            np.testing.assert_array_equal(res['peak'],[int(r[4]) for r in dev[i]['M1']])
            v=np.load(old/f'v2a/v{i}.npz')['stats'][0,0][:,[0,4,5,6]].reshape(2,16,3)
            ref=v[:,:,1]/np.maximum(1,v[:,:,2]+res['gt'][:,None]-v[:,:,1])
            cur=np.stack([res['iou'][j,:16,j] for j in range(2)])
            assert np.allclose(cur,ref,atol=.003) and np.array_equal(cur.max(1)>=.5,ref.max(1)>=.5)
            np.testing.assert_array_equal(res['rank'][:,:16].argmax(1),v[:,:,0].argmax(1))
        np.savez(out/f'{mode}-{i}.npz',**res)
        model.clear()
        if i%50==0: print(mode,i,time.monotonic()-start,torch.cuda.max_memory_allocated(),flush=True)
    print(mode,'complete',i+1,time.monotonic()-start,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
