"""EXP-016 full 1-shot workers: one sequential C2 loader per fold, indexed PIN shards."""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from external016v2 import torch, F, gf, ref, build, Head, base, methods, episodes


FOLDS=['paco_part:0','pascal_part:0','paco_part:1','pascal_part:2','paco_part:2',
       'fss:0','paco_part:3','pascal_part:3','pascal_part:1']
JOBS=FOLDS+[f'pin-{j:02d}' for j in range(36)]


def batches(source):
    # ref.episodes clears the shared RGB list on the next iteration.
    for i,ids,b,images,old in source:
        q,s=[gf.transform(im)[None] for im in images]
        m=b['support_masks'].float()
        yield i,ids,b['query_mask'],q,s,m,old


def ahead(source):
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=pool.submit(next,source,None)
        while (batch:=pending.result()) is not None:
            pending=pool.submit(next,source,None)
            yield batch


def counts(pred,truth):
    # Exactly the binary, no-ignore case of ref.Evaluator; one host transfer.
    x=torch.cat(list(pred.values())).bool()
    gt=truth.bool()
    a=(x & gt).sum((1,2))
    b=(x | gt).sum((1,2))
    n=gt.numel()
    stats=torch.stack([n-b,a,n-a,b],1).reshape(len(x),2,2,1).cpu().tolist()
    return dict(zip(pred,stats))


@torch.inference_mode()
def job_run(root,out,model,nets,key):
    ref.make_deterministic(0)
    shard=int(key[-2:]) if key.startswith('pin-') else None
    job=key if shard is None else 'partimagenet:0'
    subset=None if shard is None else range(396*shard,396*(shard+1))
    start=time.monotonic()
    pilot={r['i']:r for r in map(json.loads,(root/'transfer1'/f'{job}.jsonl').read_text().splitlines())}
    path=out/f'{key}.partial'
    count=checked=0
    torch.cuda.reset_peak_memory_stats()
    with path.open('x') as f:
        for i,ids,y,q,s,m,old in ahead(batches(episodes(job,True,subset))):
            q,s,m,truth=q.cuda(),s.cuda(),m.cuda(),y.cuda()
            m=F.interpolate(m,1024,mode='nearest')
            sm=F.adaptive_avg_pool2d(m,37).flatten(1)
            model.set_reference(s[None],m.clone())
            model.set_target(q)
            features=model.extract_img_feats()
            sam=model.extract_sam_feats()
            size=y.shape[-2:]
            if old is None or i==0:
                model.trace={'used':[]}
                with patch.object(model,'extract_img_feats',lambda:features),patch.object(model,'extract_sam_feats',lambda:sam):
                    pred,_=model.predict()
                hard=F.interpolate(pred[None].float(),size,mode='nearest')[0]
                gfscore=[v.tolist() for v in ref.Evaluator.classify_prediction(hard,{'query_mask':truth},device=q.device)]
                if old is not None: assert gfscore==old,(job,i,gfscore,old)
                old=gfscore
                model.parts=[]
            x=F.normalize(torch.cat(features).float(),dim=-1)
            masks=dict(methods(model,nets,x,sm,size))
            scores=counts(masks,truth)
            if count==0 or i in pilot:
                for k,p in masks.items():
                    assert scores[k]==[v.tolist() for v in ref.Evaluator.classify_prediction(
                        p,{'query_mask':truth},device=q.device)],(job,i,k)
            scores['GF']=old
            row=dict(i=i,ids=ids,scores=scores)
            if i in pilot:
                assert row==pilot[i],(job,i,'pilot drift',scores,pilot[i]['scores'])
                checked+=1
            print(json.dumps(row),file=f,flush=True)
            count+=1
            model.clear()
            if count%200==0 or count==1:
                print(key,count,round(time.monotonic()-start,2),'seconds',flush=True)
    expect=396 if shard is not None else (959 if job=='pascal_part:1' else 2400 if job=='fss:0' else 2500)
    assert count==expect
    info=dict(pid=os.getpid(),job=key,n=count,pilot=checked,seconds=time.monotonic()-start,
              peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),sha=ref.sha(path))
    (out/f'{key}.meta').write_text(json.dumps(info))
    path.rename(out/f'{key}.jsonl')
    print(info,flush=True)


def worker(root,out):
    torch.set_num_threads(1)
    model=build()
    nets=[]
    for k in ('M1','M7'):
        net=Head(k)
        net.load_state_dict(torch.load(root/f'r1/{k}-0.pt',weights_only=True,map_location='cpu'))
        nets.append(net.cuda().eval())
    for key in JOBS:
        try:
            with (out/f'{key}.claim').open('x') as f:
                print(os.getpid(),file=f)
        except FileExistsError:
            continue
        print('start',key,time.time(),flush=True)
        job_run(root,out,model,nets,key)


if __name__=='__main__':
    worker(Path(sys.argv[1]),Path(sys.argv[2]))
