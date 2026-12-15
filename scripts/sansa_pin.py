"""Evaluate SANSA Generalist Large on matched PartImageNet test episodes."""
import sys
import json
import hashlib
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
out = Path(sys.argv[1])
part = sys.argv[2]
weights_dir = root/'exp018_artifacts/sansa_pin_weights'
manifest = root/'exp007_artifacts/partimagenet_small_native_v3/episodes-1.jsonl'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='d5ae44e6bdfe73becd44bc95b66ba27ffe44cff701d7960f95183541ef652f5b'
rows = list(map(json.loads,manifest.read_text().splitlines()))
classes = sorted({r['category'] for r in rows})
assert len(rows)==14256 and len(classes)==40
assert all(len(r['supports'])==1 and r['query'] not in r['supports'] for r in rows)
make_deterministic(0)
torch.set_num_threads(3)
if part=='finish':
    meter = AverageMeter('partimagenet',classes,max(classes)+1)
    sums = defaultdict(lambda: np.zeros((2,2),np.int64))
    i = 0
    for j in range(4):
        with (out/f'{j}.jsonl').open() as src:
            for line in src:
                index,row,stats = json.loads(line)
                assert i==index and row==rows[i]
                z = np.array(stats,dtype=np.int64).reshape(2,2)
                assert (z[0]<=z[1]).all() and (z>=0).all()
                assert (z[0]+z[1,::-1]==518**2).all()
                c = row['category']
                sums[c] += z
                meter.update(*torch.tensor(z,device='cuda').float().unsqueeze(-1),torch.tensor([c],device='cuda'))
                i += 1
    assert i==len(rows)
    miou,fb,_ = meter.compute_iou(maxlen=len(classes))
    a = np.stack([sums[c] for c in classes])
    per = 100*a[:,0,1]/np.maximum(1,a[:,1,1])
    total = a.sum(0)
    fb64 = float((total[0]/total[1]).mean()*100)
    assert abs(per.mean()-miou)<.001 and abs(fb64-fb.item())<.001
    result = dict(seed=0,shot=1,n=i,queries=len({r['query'] for r in rows}),miou=float(per.mean()),fb=fb64,
                  official_miou=miou,official_fb=fb.item(),class_iou=dict(zip(classes,per.tolist())))
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(result)
    sys.exit(0)

shot = 1
coco = COCO(str(data/'annotations/test.json'))
for ann in coco.anns.values():
    if isinstance(ann['segmentation'],list):
        ann['segmentation'] = [p for p in ann['segmentation'] if len(p)>=6 and len(p)%2==0]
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

model = build_sansa('large',[2,3],.8,device='cuda',sam2_checkpoint=str(weights_dir/'sam2_hiera_large.pt')).cuda().eval()
weights = torch.load(weights_dir/'adapter_generalist.pth',map_location='cpu',weights_only=True)['model']
assert len(weights)==240 and set(weights)=={n for n,_ in model.named_parameters() if 'adapter' in n}
assert not model.load_state_dict(weights,strict=False).unexpected_keys
print('adapter',len(weights),sum(t.numel() for t in weights.values()))
start = int(part)*3564
with torch.inference_mode(), (out/f'{part}.partial').open('x') as stream:
    for i in range(start,start+3564):
        row=rows[i]
        c = row['category']
        image,gt = read(c,row['query'])
        imgs,masks = zip(*(read(c,i) for i in row['supports']))
        prompt = build_prompt_dict(torch.stack(masks)[None],'mask',shot,False,model.device)
        logits = model(torch.stack([*imgs,image])[None].cuda(),prompt)['pred_masks'][-1:]
        inter,union = Evaluator.classify_prediction((logits.sigmoid()>.5).float(),{'query_mask':gt[None]},model.device)
        print(json.dumps([i,row,[inter.tolist(),union.tolist()]]),file=stream,flush=True)
        if (i-start)%100==0: print(i-start+1,torch.cuda.max_memory_allocated())
(out/f'{part}.partial').rename(out/f'{part}.jsonl')
