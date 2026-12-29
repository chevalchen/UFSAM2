"""Original G7 and frozen transfer inputs. No query or parent annotations in features()."""
import cv2
from train018 import ROOT, gf, torch, base, build, Path, sys, json, time
from train019 import restore, BANK, np
from exp016v2 import plan, decode, rank, F

def center(mask):
    a=np.pad(mask.cpu().numpy().astype('uint8'),1)
    dist=cv2.distanceTransform(a,cv2.DIST_L2,5)[1:-1,1:-1]
    assert dist.max()>0
    y,x=np.unravel_index(dist.argmax(),dist.shape)
    return [int(x),int(y)]

def parent(m,ref):
    # Largest native proposal covering at least 90% of the reference.
    a=m.sum((-2,-1))
    keep=(m&ref[:,None]).sum((-2,-1))>=.9*ref.sum((-2,-1))[:,None]
    j=(a*keep).argmax(1)
    pick=m[torch.arange(len(m)),j]
    return torch.where(keep.any(1)[:,None,None],pick|ref,ref)

def semantic(x,s,ps):
    # Contrast target against non-target portions of the inferred parent
    # (local neighbourhood if the parent is indistinguishable from target).
    outer=F.adaptive_avg_pool2d(ps[:,None].float(),37).flatten(1)
    ring=(outer-s).clamp_min(0)
    near=F.max_pool2d(s.view(-1,1,37,37),7,1,3).flatten(1)-s
    ring=torch.where(ring.sum(1,True)>1,ring,near)
    def proto(w):
        return F.normalize(w@x[0],dim=-1)
    return ((proto(s)-proto(ring))@x[1].T/.07).sigmoid()

def features(model,net,ref,q,src):
    xy=torch.tensor([center(m) for m in src],device='cuda')
    model.set_reference(ref.cuda()[None,None],src[0].clone()[None,None])
    model.set_target(q.cuda()[None])
    x=F.normalize(torch.cat(model.extract_img_feats()).float(),dim=-1)
    s=F.adaptive_avg_pool2d(src[:,None],37).flatten(1)
    p=net(x,s,base(x))
    pos,_,dense,_,_=plan(p,torch.ones_like(p))
    model.extract_sam_feats()
    pr=model.predictor
    m=torch.cat([decode(pr,pos[:,:3],[1]*3),decode(pr,pos[:,:1],[1],dense)],1)
    score=rank(m,p)[0]
    j=torch.arange(len(m),device='cuda')
    point=torch.zeros_like(m[:,0])
    point[j,pos[:,0]//37*14+7,pos[:,0]%37*14+7]=True
    pq=parent(m,point)
    model.clear()
    pr.set_image((ref.permute(1,2,0)*255).round().byte().numpy())
    logits=pr._predict(xy[:,None].float(),torch.ones_like(xy[:,:1],dtype=torch.int),
                       multimask_output=True,return_logits=True)[0]
    ps=parent(logits>0,src.bool())
    # GraCo-inspired response range with SAM2 first multi output, no GT parent.
    r=logits[:,0].sigmoid()
    def span(z):
        return r.masked_fill(~z,0).amax((1,2))-r.masked_fill(~z,1).amin((1,2))
    gr=(span(src.bool())/span(ps).clamp_min(1e-6)).clamp(0,1)
    pr.reset_predictor()
    return dict(p=p,sem=semantic(x,s,ps),xy=xy,pos=pos[:,:3],score=score,
                area=src.mean((1,2)),ps=ps.float().mean((1,2)),pq=pq.float().mean((1,2)),gr=gr),m,point

@torch.inference_mode()
def run(out,w,n,smoke,splits='ABCH'):
    model=build()
    net=restore(None,'D3','F6_0')
    start=time.monotonic()
    for name in splits:
        ds=json.loads((BANK/f'{name}.json').read_text())
        for i in (range(1) if smoke else range(w,len(ds['rows']),n)):
            a,b,*cats=ds['rows'][i]
            if name=='D3' and i in (134,745,957,1660,2365,2395):
                continue  # Empty target or support in the original parent crop.
            ref,s=gf.frame(ds['parents'][str(a)],cats+[-1],1024)
            q,y=gf.frame(ds['parents'][str(b)],cats+[-1],518)
            d,m,point=features(model,net,ref,q,torch.stack(s[:-1]))
            gt=torch.stack(y[:-1]).bool()
            d.update(hit=(point & gt).any((1,2)),truth=gt.float().mean((1,2)),
                     true_ps=s[-1].mean().expand(len(gt)),true_pq=y[-1].mean().expand(len(gt)),
                     native=(m & gt[:,None]).sum((2,3))/(m|gt[:,None]).sum((2,3)).clamp_min(1))
            v={k:z.cpu().numpy() for k,z in d.items()}
            assert all(np.isfinite(z).all() for z in v.values())
            with (out/f'{name}{i}.npz').open('xb') as f:
                np.savez(f,row=ds['rows'][i],**v)
            if i//n%25==0: print(name,i,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
    print('completed',w)

if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=='smoke')
