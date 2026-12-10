"""Build parent-linked, image-disjoint PACO-LVIS paired tasks."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import random
import zipfile

ROOT = Path('/data6/chensq/UFSAM2/exp012_artifacts')
DATA = Path('/data6/chensq/datasets/PACO-Part/coco')


def prepare(split, archive, out, forbidden):
    member = next(n for n in archive.namelist() if n.endswith(f'_{split}.json') and '__MACOSX' not in n)
    with archive.open(member) as stream:
        data = json.load(stream)
    names = {c['id']:c['name'] for c in data['categories']}
    images = {i['id']:i for i in data['images']}
    parents = {}
    for a in data['annotations']:
        if ':' in names[a['category_id']] or a['image_id'] in forbidden or not a['area']: continue
        path = Path(images[a['image_id']]['coco_url']).parts[-2:]
        if not DATA.joinpath(*path).is_file(): continue
        parents[a['id']] = dict(image=a['image_id'],path='/'.join(path),category=a['category_id'],
                                box=a['bbox'],mask=a['segmentation'],parts={})
    for a in data['annotations']:
        if ':' not in names[a['category_id']] or not a['area']: continue
        p = parents.get(a.get('obj_ann_id'))
        if p is None: continue
        assert p['image']==a['image_id'] and names[p['category']]==names[a['category_id']].split(':')[0]
        p['parts'].setdefault(a['category_id'],[]).append(a['segmentation'])
    groups = defaultdict(list)
    for pid,p in parents.items():
        keys = sorted(p['parts'])
        for a,b in [(-1,k) for k in keys]+list(itertools.combinations(keys,2)):
            groups[p['category'],a,b].append(pid)
    rng=random.Random(120)
    rows=[[],[]]
    counts=[0,0]
    for (_,a,b),ids in sorted(groups.items()):
        byimage=defaultdict(list)
        for pid in ids: byimage[parents[pid]['image']].append(pid)
        image_ids=sorted(byimage)
        if len(image_ids)<2: continue
        kind=int(a!=-1)
        counts[kind]+=len(ids)**2-sum(len(v)**2 for v in byimage.values())
        for i,img in enumerate(image_ids):
            other=image_ids[(i+rng.randrange(1,len(image_ids)))%len(image_ids)]
            rows[kind].append([rng.choice(byimage[img]),rng.choice(byimage[other]),a,b])
    selected=[]
    for pool in rows:
        rng.shuffle(pool)
        selected.extend(pool[:(600 if split=='train' else 250)])
    rng.shuffle(selected)
    assert all(any(r[2]==a for r in selected) for a in [-1]) and any(r[2]!=-1 for r in selected)
    used={pid for row in selected for pid in row[:2]}
    (out/f'{split}.json').write_text(json.dumps(dict(parents={k:parents[k] for k in used},pairs=selected)))
    info=dict(split=split,linked_parents=sum(bool(p['parts']) for p in parents.values()),eligible_ordered_tasks=counts,
              sampled_tasks=[sum((r[2]!=-1)==bool(i) for r in selected) for i in range(2)],source=member)
    print(info,flush=True)
    return set(images), info


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    out=parser.parse_args().output
    out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(ROOT/'raw/verified.zip') as archive:
        ids,val=prepare('val',archive,out,set())
        _,train=prepare('train',archive,out,ids)
    (out/'counts.json').write_text(json.dumps([train,val],indent=2))
