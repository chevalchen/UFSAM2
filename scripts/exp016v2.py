"""Prompt interventions from one response field. No query labels in proposals or ranking."""
import hashlib
import json
import sys
import time
from pathlib import Path

from cache015 import base as gf, build, datasets, torch, np, grid, F
from train016 import Head, base, load

HEADS = ('M1','M5','M7')
POOLS = dict(B0=[0], B1=[0,1,2,3], B2=[4], B3=[5], B4=[6], B5=[7], B6=[8],
             Spread=[0,1,2,3], Mix=[0,4,5,6], Feedback=[0,5,7,8],
             All=[0,1,2,3,4,5,6,7,8])


def coordinates(ids):
    return torch.stack([ids%37,ids//37],-1)


def peaks(z,n,r,first=None):
    # Greedy distinct maxima with fixed Euclidean suppression radius.
    xy=coordinates(torch.arange(1369,device=z.device))
    ids=[]
    for j in range(n):
        k=first if j==0 and first is not None else z.argmax(1)
        ids.append(k)
        z=z.masked_fill(((xy-xy[k,None])**2).sum(-1)<r*r,-torch.inf)
    return torch.stack(ids,1)


def decode(predictor,ids,labels,mask=None,native=None):
    # Read the same four SAM2 tokens before the single/multimask slice.
    xy=((coordinates(ids)*14+7).float()*(1024/518)).round()
    lab=torch.as_tensor(labels,dtype=torch.int,device=ids.device).expand_as(ids)
    enc=predictor.model.sam_prompt_encoder
    dec=predictor.model.sam_mask_decoder
    assert not dec.dynamic_multimask_via_stability
    sp,de=enc(points=(xy,lab),boxes=None,masks=mask)
    feats=predictor._features
    low=dec.predict_masks(image_embeddings=feats['image_embed'],image_pe=enc.get_dense_pe(),
        sparse_prompt_embeddings=sp,dense_prompt_embeddings=de,repeat_image=True,
        high_res_features=feats['high_res_feats'])[0]
    masks=predictor._transforms.postprocess_masks(low,predictor._orig_hw[0])
    hard=masks>predictor.mask_threshold
    if native is not None:
        native.append(hard)
    return grid(hard)


def rank(m,p):
    occ=F.avg_pool2d(m.float(),14).flatten(2)
    value=2*(occ*p[:,None]).sum(-1)/(occ.sum(-1)+p[:,None].sum(-1)).clamp_min(1e-6)
    return value,occ


def plan(p,parent):
    first=p.topk(5,dim=1).indices[:,0]
    pos=peaks(p,4,4,first)
    rel=p/p.amax(1,keepdim=True).clamp_min(1e-6)
    # Prefer near-object non-target cells, keeping a buffer around positive peaks.
    xy=coordinates(torch.arange(1369,device=p.device))
    dist=((xy[None,None]-xy[pos[:,:3],None])**2).sum(-1)
    near=dist[:,0].float().sqrt()
    negscore=parent*(1-rel)*torch.exp(-near/12)
    neg=peaks(negscore.masked_fill(dist.amin(1)<9,-1),2,5)
    dense=F.interpolate(((rel-.45)*12).reshape(-1,1,37,37),256,mode='bilinear',align_corners=False)
    return pos,neg,dense,rel,dist


def generate(predictor,p,parent):
    pos,neg,dense,rel,dist=plan(p,parent)
    m=decode(predictor,pos[:,:1],[1])
    val,occ=rank(m,p)
    yield m,val
    # Correct the strongest disagreement with the selected B0 mask.
    old=occ[torch.arange(len(p),device=p.device),val.argmax(1)]
    err=(rel-old).abs().masked_fill(dist[:,0]<4,-1)
    fix=err.argmax(1,keepdim=True)
    sign=(rel.gather(1,fix)>old.gather(1,fix)).int()
    for j in range(1,4):
        m=decode(predictor,pos[:,j:j+1],[1])
        yield m,rank(m,p)[0]
    for ids,lab,prior in [(pos[:,:3],[1,1,1],None),
                           (torch.cat([pos[:,:1],neg],1),[1,0,0],None),
                           (pos[:,:1],[1],dense),
                           (torch.cat([pos[:,:3],neg],1),[1,1,1,0,0],dense)]:
        m=decode(predictor,ids,lab,prior)
        yield m,rank(m,p)[0]
    ids=torch.cat([pos[:,:1],fix],1)
    labels=torch.cat([torch.ones_like(sign),sign],1)
    m=decode(predictor,ids,labels)
    yield m,rank(m,p)[0]


@torch.inference_mode()
def run(root,out,shard):
    ds,_=datasets()
    model=build()
    nets={}
    rows=[]
    for seed in range(3):
        rows.append(json.loads((root/f'r1/dev-{seed}.json').read_text()))
        for k in HEADS:
            net=Head(k)
            net.load_state_dict(torch.load(root/f'r1/{k}-{seed}.pt',weights_only=True,map_location='cpu'))
            nets[seed,k]=net.cuda().eval()
    hashes={p:h for h,p in (l.split() for l in (root/'cache1/data.sha256').read_text().splitlines())}
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (out/f'{shard}.jsonl').open('x') as stream:
        for i,(_,q,a,b) in enumerate(ds['pairs']):
            if i%2!=shard: continue
            path=f'data/val-{i}.pt'
            assert hashlib.sha256((root/'cache1'/path).read_bytes()).hexdigest()==hashes[path]
            x,s,t,hit=load(root/'cache1','val',i)
            x,s=x.cuda(),s[:2].cuda()
            logits=base(x)
            pred=[net(x,s,logits) for net in nets.values()]
            p=torch.cat([v for v,_ in pred])
            # Fixed-head control uses a neutral prior, not its untrained parent classifier.
            parent=torch.cat([z[1].expand(2,-1) if k!='M1' else torch.ones_like(z)
                              for (_,k),(_,z) in zip(nets,pred)])
            idx=np.array([[int(v[4]) for v in rows[seed][i][k]] for seed,k in nets])
            np.testing.assert_array_equal(p.topk(5,dim=1).indices[:,0].cpu().numpy(),idx.ravel())
            query,target=gf.frame(ds['parents'][str(q)],(a,b),518)
            model.set_target(query.cuda()[None])
            model.extract_sam_feats()
            truth=torch.stack(target).bool().repeat(len(nets),1,1)[:,None]
            stats=[]
            for mask,rankval in generate(model.predictor,p,parent):
                tp=(mask&truth).sum((-1,-2))
                area=mask.sum((-1,-2))
                stats.append(torch.stack([rankval,tp,area],-1))
            z=torch.stack(stats,1).cpu().numpy()
            assert np.isfinite(z).all() and z.shape==(18,9,4,3)
            np.savez(out/f'v{i}.npz',stats=z.reshape(3,3,2,9,4,3),
                     gt=truth[:2].sum((1,2,3)).cpu().numpy(),parts=a!=-1,
                     hit=np.array([[v[1] for v in rows[seed][i][k]] for seed,k in nets]).reshape(3,3,2))
            print(i,file=stream,flush=True)
            model.clear()
            if i//2%25==0: print(i,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
    print('finished',shard,time.monotonic()-start,torch.cuda.max_memory_allocated())


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
