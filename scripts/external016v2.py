"""Frozen 1-shot transfer. Reuse C2 by exact episode identity; add GF on PartImageNet."""
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from pycocotools.coco import COCO
from exp016v2 import plan,decode,rank,Head,base,build,torch,F,np,gf
import exp014_full as ref


PIN = ref.ROOT/'exp007_artifacts/partimagenet_small_native_v3/episodes-1.jsonl'


def partimagenet(full,indices=None):
    # EXP-007 d48ead5: filter polygons and crop the union of all valid parts.
    data=Path('/data6/chensq/datasets/partimagenet')
    coco=COCO(str(data/'annotations/test.json'))
    rows=list(map(json.loads,PIN.read_text().splitlines()))
    assert len(rows)==14256
    for a in coco.anns.values():
        if isinstance(a['segmentation'],list):
            a['segmentation']=[p for p in a['segmentation'] if len(p)>=6 and len(p)%2==0]
    def read(c,i):
        d=coco.imgs[i]
        name=d['file_name']
        y=np.zeros((d['height'],d['width']),np.uint8)
        obj=y.copy()
        for a in coco.imgToAnns[i]:
            if not a['segmentation'] or a['iscrowd'] or a['area']<=0: continue
            m=coco.annToMask(a)
            obj|=m
            if a['category_id']==c: y|=m
        box=Image.fromarray(obj).getbbox()
        with Image.open(data/'images/test'/name.split('_')[0]/name) as im:
            rgb=im.convert('RGB').crop(box)
        y=Image.fromarray(y).crop(box).resize((518,518),Image.Resampling.NEAREST)
        return rgb,torch.tensor(np.array(y)).float()
    rng=np.random.default_rng(16)
    keep=set()
    for c in sorted(set(r['category'] for r in rows)):
        ids=[i for i,r in enumerate(rows) if r['category']==c]
        keep.update(rng.choice(ids,4,replace=False).tolist())
    for i,r in enumerate(rows):
        if indices is not None and i not in indices: continue
        if not full and i not in keep: continue
        c=r['category']
        assert len(r['supports'])==1 and r['query']!=r['supports'][0]
        q,y=read(c,r['query'])
        s,m=read(c,r['supports'][0])
        yield i,dict(r,class_id=c),dict(query_mask=y[None],support_masks=m[None,None]),[q,s],None


def episodes(job,full,indices=None):
    name,fold=job.split(':')
    if name=='partimagenet':
        yield from partimagenet(full,indices)
        return
    ds=ref.dataset(name,int(fold))
    path=ref.ROOT/f'exp014_artifacts/c2/{job}.jsonl'
    assert ref.sha(path)==json.loads(path.with_suffix('.json').read_text())['output_sha']
    old=list(map(json.loads,path.read_text().splitlines()))
    assert len(ds)==len(old)
    for i,ids,b,images in ref.episodes(ds,name):
        assert ids==old[i]['ids']
        if not full:
            if name=='fss':
                if i%15: continue
            elif i>=40: break
        yield i,ids,b,images,[old[i]['inter'],old[i]['union']]


def methods(model,nets,x,s,size):
    logits=base(x)
    pred=[net(x,s,logits) for net in nets]
    p=torch.cat([v for v,_ in pred])
    parent=torch.stack([torch.ones_like(p[0]),pred[1][1][1]])
    pos,neg,dense,_,_=plan(p,parent)
    native=[]
    values=[]
    for ids,lab,prior in [(pos[:,:1],[1],None),(pos[:,:3],[1,1,1],None),
                          (torch.cat([pos[:,:1],neg],1),[1,0,0],None),(pos[:,:1],[1],dense)]:
        m=decode(model.predictor,ids,lab,prior,native)
        values.append(rank(m,p)[0])
    cand=torch.cat(native,1)
    val=torch.cat(values,1)
    assert torch.isfinite(val).all()
    for n,k in enumerate(('M1','M7')):
        for mode,lo,hi in [('B0',0,4),('B4',12,16),('Mix',0,16)]:
            idx=lo+val[n,lo:hi].argmax()
            yield k+mode,F.interpolate(cand[n,idx][None,None].float(),size,mode='nearest')[0]


@torch.inference_mode()
def run(root,out,full,jobs):
    model=build()
    nets=[]
    for k in ('M1','M7'):
        net=Head(k)
        net.load_state_dict(torch.load(root/f'r1/{k}-0.pt',weights_only=True,map_location='cpu'))
        nets.append(net.cuda().eval())
    for job in jobs:
        ref.make_deterministic(0)
        start=time.monotonic()
        with (out/f'{job}.jsonl').open('x') as f:
            for i,ids,b,images,old in episodes(job,full):
                q,s=[gf.transform(im)[None].cuda() for im in images]
                m=F.interpolate(b['support_masks'].float().cuda(),1024,mode='nearest')
                sm=F.adaptive_avg_pool2d(m,37).flatten(1)
                model.set_reference(s[None],m.clone())
                model.set_target(q)
                features=model.extract_img_feats()
                sam=model.extract_sam_feats()
                size=b['query_mask'].shape[-2:]
                def classify(v):
                    return [t.tolist() for t in ref.Evaluator.classify_prediction(v,b,device=v.device)]
                if old is None or i==0:
                    model.trace={'used':[]}
                    with patch.object(model,'extract_img_feats',lambda:features),patch.object(model,'extract_sam_feats',lambda:sam):
                        pred,_=model.predict()
                    gfscore=classify(F.interpolate(pred[None].float(),size,mode='nearest')[0])
                    if old is not None: assert gfscore==old
                    old=gfscore
                    model.parts=[]
                x=F.normalize(torch.cat(features).float(),dim=-1)
                scores={k:classify(y) for k,y in methods(model,nets,x,sm,size)}
                scores['GF']=old
                print(json.dumps(dict(i=i,ids=ids,scores=scores)),file=f,flush=True)
                model.clear()
        print(job,time.monotonic()-start,torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    assert sys.argv[3] in ('pilot','full')
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='full',sys.argv[4:])
