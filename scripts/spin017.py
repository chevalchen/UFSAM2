"""COCO semantic chains from SPIN test on the local PartImageNet images."""
from collections import defaultdict,Counter
from pathlib import Path
import json,zipfile,random
from PIL import Image
from pycocotools import mask as masks
import numpy as np
import torch
from run_exp014 import transform

ROOT=Path('/data6/chensq/datasets/partimagenet/images')


def chains(out, shard=0, workers=1):
    files={p.stem:p for p in ROOT.glob('*/*/*.JPEG')}
    levels=[]
    with zipfile.ZipFile(out.parent/'spin-official.zip') as z:
        for level in ('wholes','parts','subparts'):
            data=json.loads(z.read(f'spin_jsons_for_coco/spin_test_{level}.json'))
            if levels: assert imgs==data['images']
            imgs=data['images']
            table=defaultdict(dict)
            for a in data['annotations']:
                if a['iscrowd'] or not a['area']: continue
                group=table[a['image_id']]
                c=a['category_id']
                r=a['segmentation']
                r['counts']=r['counts'].encode()
                group[c]=masks.merge([group[c],r]) if c in group else r
            levels.append(table)
    assert len(imgs)==1040
    groups=defaultdict(list)
    counts=Counter()
    lookup={}
    for im in imgs:
        i=im['id']
        f=files.get(im['file_name'])
        if f is None:
            counts['missing']+=1
            continue
        wh,pa,sub=[t[i] for t in levels]
        if len(wh)!=1 or not pa or not sub: continue
        whole=next(iter(wh.values()))
        lookup[i]=(f,whole,pa,sub)
        # Intersection divided by subpart area, not enclosing-box overlap.
        coverage=masks.iou(list(sub.values()),list(pa.values()),[1]*len(pa))
        contained=masks.iou(list(pa.values()),[whole],[1])[:,0]
        for u,row in zip(sub,coverage):
            counts['subparts']+=1
            j=int(row.argmax())
            if row[j]<.9 or contained[j]<.9 or (row>=.9).sum()!=1:
                counts['uncertain']+=1
                continue
            p=list(pa)[j]
            if masks.area(sub[u])>=masks.area(pa[p]) or masks.area(pa[p])>=masks.area(whole):
                counts['degenerate']+=1
                continue
            groups[p,u].append(i)
    rng=random.Random(17)
    rows=[]
    for (p,u),ids in sorted(groups.items(),key=lambda v:(len(v[1]),v[0])):
        if len(ids)<2: continue
        rng.shuffle(ids)
        for j,q in enumerate(ids[:3]):
            s=ids[(j+1)%len(ids)]
            assert s!=q and lookup[s][0]!=lookup[q][0]
            rows.append(dict(s=s,q=q,p=p,u=u,files=[str(lookup[k][0].relative_to(ROOT)) for k in (s,q)]))
    counts.update(dict(pairs=len(rows),images=len(lookup),query_images=len({r['q'] for r in rows}),
                       subcats=len({r['u'] for r in rows}),test_in_pair=sum(any(f.startswith('test/') for f in r['files']) for r in rows)))
    if shard==0:
        (out/'spin.json').write_text(json.dumps(dict(rows=rows,audit=counts)))
    print(counts,flush=True)
    def frame(i,p,u,size):
        f,whole,pa,sub=lookup[i]
        y=[Image.fromarray(masks.decode(r)) for r in (whole,pa[p],sub[u])]
        box=y[0].getbbox()
        with Image.open(f) as im:
            assert im.size==y[0].size
            x=transform(im.convert('RGB').crop(box))
        def crop(m):
            return np.array(m.crop(box).resize((size,size),Image.Resampling.NEAREST))
        other=[crop(Image.fromarray(masks.decode(v))) for k,v in sub.items() if k!=u and masks.iou([v],[pa[p]],[1])[0,0]>=.9]
        return x,torch.from_numpy(np.stack(list(map(crop,y)))).float().cuda(),other
    for i,r in enumerate(rows):
        if i%workers!=shard: continue
        p,u=r['p'],r['u']
        s,m,_=frame(r['s'],p,u,1024)
        q,y,other=frame(r['q'],p,u,518)
        yield i,s,m,q,y,other
