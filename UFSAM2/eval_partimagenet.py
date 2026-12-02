"""Evaluate native Small on matched PartImageNet test episodes."""
import sys
import json
import random
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
import torch
from torchvision import transforms
from util.commons import make_deterministic
from util.metrics import AverageMeter, Evaluator
from util.promptable_utils import build_prompt_dict
from models.sansa.sansa import build_sansa

root = Path('/data6/chensq/UFSAM2')
data = Path('/data6/chensq/datasets/partimagenet')
shot = int(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
make_deterministic(0)
torch.set_num_threads(4)
coco = COCO(str(data/'annotations/test.json'))
pool = defaultdict(set)
available = {i for i, info in coco.imgs.items()
             if (data/'images/test'/info['file_name'].split('_')[0]/info['file_name']).is_file()}
for ann in coco.anns.values():
    if ann['image_id'] not in available:
        continue
    if isinstance(ann['segmentation'], list):
        ann['segmentation'] = [poly for poly in ann['segmentation']
                               if len(poly) >= 6 and len(poly) % 2 == 0]
        if not ann['segmentation']:
            continue
    if not ann['iscrowd'] and ann['area'] > 0:
        pool[ann['category_id']].add(ann['image_id'])
classes = sorted(c for c in pool if len(pool[c]) >= 6)
rows = []
for c in classes:
    ids = sorted(pool[c])
    for q in ids:
        supports = random.Random(f'0:{c}:{q}').sample([i for i in ids if i != q],5)
        rows.append(dict(category=c,query=q,supports=supports[:shot]))
with (out/f'episodes-{shot}.jsonl').open('w') as f:
    for row in rows:
        print(json.dumps(row),file=f)
print('episodes',len(rows),'classes',len(classes),flush=True)
transform = transforms.Compose([transforms.Resize((518,518)),transforms.ToTensor(),
                                transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

@lru_cache(48)
def read(c,idx):
    info = coco.imgs[idx]
    name = info['file_name']
    target = np.zeros((info['height'],info['width']),np.uint8)
    obj = target.copy()
    for a in coco.imgToAnns[idx]:
        if not a['segmentation'] or a['iscrowd'] or a['area'] <= 0: continue
        mask = coco.annToMask(a)
        obj |= mask
        if a['category_id']==c: target |= mask
    box = Image.fromarray(obj).getbbox()
    with Image.open(data/'images/test'/name.split('_')[0]/name) as im:
        rgb = transform(im.convert('RGB').crop(box))
    mask = Image.fromarray(target).crop(box).resize((518,518),Image.Resampling.NEAREST)
    return rgb,torch.tensor(np.array(mask)).float()

model = build_sansa('small',[2,3],.8,device='cuda',sam2_checkpoint='/data6/chensq/SANSA/pretrain/sam2_hiera_small.pt').cuda().eval()
weights = torch.load(root/'exp008_artifacts/train_v1/checkpoint0004.pth',map_location='cpu',weights_only=False)['model']
assert set(weights)=={n for n,_ in model.named_parameters() if 'adapter' in n}
model.load_state_dict(weights,strict=False)
meter = AverageMeter('partimagenet',classes,max(classes)+1)
with torch.no_grad():
    for step,row in enumerate(rows,1):
        c = row['category']
        image,gt = read(c,row['query'])
        imgs,masks = zip(*(read(c,i) for i in row['supports']))
        prompt = build_prompt_dict(torch.stack(masks)[None],'mask',shot,False,model.device)
        logits = model(torch.stack([*imgs,image])[None].cuda(),prompt)['pred_masks'][-1:]
        inter,union = Evaluator.classify_prediction((logits.sigmoid()>.5).float(),{'query_mask':gt[None]},model.device)
        meter.update(inter,union,torch.tensor([c],device='cuda'))
        if step==1 or step%250==0: print(step,'/',len(rows),flush=True)
miou,fb,ious = meter.compute_iou(maxlen=len(classes))
result = dict(shots=shot,episodes=len(rows),queries=len({r['query'] for r in rows}),miou=miou,fb_iou=fb.item(),class_iou=dict(zip(classes,ious.tolist())))
(out/f'result-{shot}.json').write_text(json.dumps(result,indent=2))
print(result)
