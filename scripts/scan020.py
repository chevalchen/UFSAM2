"""Record all support and query controls. Frozen M1 prompts come only from native020."""
import sys, time, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from run_exp014 import frame, build_sam2, SAM2ImagePredictor

ROOT=Path('/data6/chensq/UFSAM2')
U=ROOT/'exp020_artifacts/deps/u.pt'

def image(pr,x):
    pr.set_image((x.permute(1,2,0)*255).round().byte().numpy())

def scan(pr,xy,prior=None):
    # Batched control values for fixed point prompts, no GT.
    result=[]
    for i,coords in enumerate(xy):
        v=[]
        for start in (1,6):
            g=torch.arange(start,start+5,device='cuda',dtype=torch.float32)[:,None]/10
            pts=coords[None].expand(5,-1,-1).float()
            lab=torch.ones(pts.shape[:2],device='cuda',dtype=torch.int)
            mask=None if prior is None else prior[i:i+1].expand(5,-1,-1,-1)
            logits=pr._predict(pts,lab,mask_input=mask,multimask_output=False,
                               return_logits=True,gra=g,granularity=None)[0]
            assert logits.shape==(5,1,1024,1024) and torch.isfinite(logits).all()
            v.append(logits[:,0])
        result.append(torch.cat(v))
    return torch.stack(result)

def iou(m,gt):
    return (m & gt[:,None]).sum((-2,-1))/(m | gt[:,None]).sum((-2,-1)).clamp_min(1)

def dice(occ,v):
    return 2*(occ*v[:,None]).sum(-1)/(occ.sum(-1)+v[:,None].sum(-1)).clamp_min(1e-6)

def assess(logit,target,p,sem,thr):
    masks=F.interpolate((logit>thr).float(),518,mode='nearest').bool()
    occ=F.avg_pool2d(masks.float(),14).flatten(2)
    return torch.stack([dice(occ,p),dice(occ,sem),occ.mean(-1),iou(masks,target)],-1)

@torch.inference_mode()
def run(out,w,n,smoke,prior,splits='ABCH'):
    torch.manual_seed(0)
    m=build_sam2('configs/unsamv2_small.yaml',str(U),apply_postprocessing=False)
    pr=SAM2ImagePredictor(m.eval(),mask_threshold=-1,max_hole_area=0,max_sprinkle_area=0)
    print('decoder',type(m.sam_mask_decoder),m.sam_mask_decoder.num_mask_tokens)
    assert m.sam_mask_decoder.num_mask_tokens==5
    start=time.monotonic()
    for name in splits:
        ds=json.loads((ROOT/f'exp018_artifacts/a1/{name}.json').read_text())
        for i in (range(1) if smoke else range(w,len(ds['rows']),n)):
            row=ds['rows'][i]
            if name=='D3' and i in (134,745,957,1660,2365,2395):
                continue
            a,b,*cats=row
            with np.load(prior/f'{name}{i}.npz') as data:
                assert data['row'].tolist()==row
                p,sem,xy,pos=[torch.from_numpy(data[k]).cuda() for k in ('p','sem','xy','pos')]
            ref,s=frame(ds['parents'][str(a)],cats,1024)
            q,y=frame(ds['parents'][str(b)],cats,518)
            image(pr,ref)
            sl=scan(pr,xy[:,None])
            support=torch.stack([iou(sl>thr,torch.stack(s).bool()) for thr in (-1,0)])
            if smoke:
                assert (sl[:,0]-sl[:,-1]).abs().max()>.001
                # Official single-control call against batched sparse-only path.
                g=torch.tensor([[.5]],device='cuda')
                single=pr._predict(xy[:1,None].float(),torch.ones((1,1),device='cuda',dtype=torch.int),
                      mask_input=None,multimask_output=False,return_logits=True,gra=g,granularity=g)[0]
                diff=((single[0,0]>-1)!=(sl[0,4]>-1)).float().mean().item()
                print('batch disagreement',diff)
                assert diff<.002
            del sl
            image(pr,q)
            coords=((torch.stack([pos%37,pos//37],-1)*14+7).float()*(1024/518)).round()
            rel=p/p.amax(1,keepdim=True).clamp_min(1e-6)
            dense=F.interpolate(((rel-.45)*12).reshape(-1,1,37,37),256,mode='bilinear',align_corners=False)
            logits=torch.cat([scan(pr,coords),scan(pr,coords[:,:1],dense)],1)
            gt=torch.stack(y).bool()
            val=torch.stack([assess(logits,gt,p,sem,thr) for thr in (-1,0)])
            assert torch.isfinite(val).all() and val.shape==(2,len(cats),20,4)
            with (out/f'{name}{i}.npz').open('xb') as f:
                np.savez(f,row=row,support=support.cpu().numpy(),val=val.cpu().numpy())
            del logits
            if i//n%25==0: print(name,i,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
    print('completed',w)

if __name__=='__main__':
    torch.set_num_threads(1)
    run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=='smoke',Path(sys.argv[5]))
