"""Run from the experiment checkout with GF-SAM and SAM2 on PYTHONPATH."""
import json
import sys
import time
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as masks
from torchvision import transforms
from matcher import GFSAM as gf
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from segment_anything.utils.transforms import ResizeLongestSide
from exp012_pairs import DATA, ROOT


class Empty(Exception):
    pass


class Predictor(SAM2ImagePredictor):
    def __init__(self, model):
        super().__init__(model)
        model.mask_threshold = self.mask_threshold
        self.transform = ResizeLongestSide(model.image_size)

    @property
    def features(self):
        return self.get_image_embedding()

    def predict_torch(self, point_coords, point_labels, features, multimask_output):
        assert features is self.features and not multimask_output
        assert point_coords.shape[1:] == (1, 2)
        return (*self._predict(point_coords.float(), point_labels,
                               multimask_output=False, return_logits=True), None)


class Probe(gf.GFSAM):
    def generate_sam_masks(self, *args):
        self.parts = super().generate_sam_masks(*args)
        if not self.parts:
            raise Empty
        return self.parts

    def predict(self):
        try:
            return super().predict()
        except Empty:  # upstream leaves selected_points undefined
            return torch.zeros(1, *self.input_size, device=self.device), (
                np.empty((0, 2)), torch.empty(0, device=self.device))


def build():
    def small(checkpoint):
        return build_sam2('configs/sam2/sam2_hiera_s.yaml', checkpoint,
                          apply_postprocessing=False)
    args = SimpleNamespace(device='cuda', dinov2_size='vit_large',
                           dinov2_weights=str(ROOT.parent/'dinov2/dinov2_vitl14_pretrain.pth'),
                           sam_size='small', sam_weights='/data6/chensq/SANSA/pretrain/sam2_hiera_small.pt')
    with patch.dict(gf.sam_model_registry, small=small), patch.object(gf, 'SamPredictor', Predictor), patch.object(gf, 'GFSAM', Probe):
        return gf.build_model(args)


transform = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor()])


# EXP-012 parent crop and annotation decoding
def frame(parent, classes, size):
    with Image.open(DATA/parent['path']) as im:
        x,y,w,h=parent['box']
        box=(max(0,int(x)),max(0,int(y)),min(im.width,int(np.ceil(x+w))),min(im.height,int(np.ceil(y+h))))
        rgb=transform(im.convert('RGB').crop(box))
    targets=[]
    for cat in classes:
        segments=[parent['mask']] if cat==-1 else parent['parts'][str(cat)]
        height,width=im.height,im.width
        rles=[]
        for seg in segments:
            if isinstance(seg,list):
                rles.extend(masks.frPyObjects(seg,height,width))
            else:
                rles.append(seg)
        rle=masks.merge(rles)
        m=Image.fromarray(masks.decode(rle)).crop(box).resize((size,size),Image.Resampling.NEAREST)
        targets.append(torch.from_numpy(np.array(m)).cuda().float())
    return rgb,targets


def checks(model):
    features = model.extract_sam_feats()
    xy = model.predictor.transform.apply_coords(np.array([[7, 23], [31, 9]]), (37, 37))
    np.testing.assert_array_equal(xy.astype(int), [[193, 636], [857, 249]])
    def decode(points):
        return model.generate_sam_masks(features, points, np.ones(len(points), np.int32))[0]
    batch = decode(xy)
    assert batch.shape == (2, 1, 1024, 1024)
    separate = torch.cat([decode(p[None]) for p in xy])
    diff = (batch != separate).float().mean((1, 2, 3))
    assert diff.max() < .001 and not torch.equal(batch[0], batch[1])
    find = model.find_points
    with patch.object(model, 'find_points', lambda sim, f: find(sim*0, f)):
        pred, (points, selected) = model.predict()
        assert not len(points) and not len(selected) and not pred.any()
    print('checks passed, batch pixel disagreement', diff.tolist())


def metrics(pred, target, parent, model, xy, selected):
    target, parent = target.bool(), parent.bool()
    def scale(m):
        return F.interpolate(m.float(), (518, 518), mode='nearest')[:, 0].bool()
    def iou(m):
        return (m & target).sum((-2,-1)) / (m | target).sum((-2,-1)).clamp_min(1)
    final = scale(pred[None])[0]
    best = max((iou(scale(m)).max().item() for m in model.parts), default=0.)
    x, y = (xy.astype(int)*518//1024).T
    hits = int(target[y, x].sum())
    inside = parent & ~target
    return dict(n=len(x), hits=hits, best=best, final=iou(final).item(),
                recall=float((final & target).sum()/target.sum().clamp_min(1)),
                leakage=float((final & inside).sum()/inside.sum().clamp_min(1)),
                xy=xy.astype(int).tolist(), selection=selected.tolist())


@torch.inference_mode()
def main():
    logging.basicConfig(level=logging.INFO)
    torch.manual_seed(0)
    np.random.seed(0)
    output, mode = sys.argv[1:]
    ds = json.loads((ROOT/'pilot_v1/val.json').read_text())
    model = build()
    counts = {True:0, False:0}
    with open(output, 'x') as stream:
        for i, (s,q,a,b) in enumerate(ds['pairs']):
            if mode in ("0","1") and i%2 != int(mode):
                continue
            if mode == 'smoke' and counts[a == -1] >= 2:
                continue
            counts[a == -1] += 1
            ref, sources = frame(ds['parents'][str(s)], (a,b), 1024)
            query, (t,u,parent) = frame(ds['parents'][str(q)], (a,b,-1), 518)
            ref, query = ref.cuda(), query.cuda()
            for slot, (source,target) in enumerate(zip(sources, (t,u))):
                if mode == 'smoke' and i == slot == 0:
                    model.set_reference(ref[None,None], source.clone()[None,None])
                    model.set_target(query[None])
                    checks(model)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                model.set_reference(ref[None,None], source[None,None])
                model.set_target(query[None])
                pred, (xy, selected) = model.predict()
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                peak = torch.cuda.max_memory_allocated()
                row = metrics(pred,target,parent,model,xy,selected)
                row.update(i=i, pair=[s,q,a,b], slot=slot, seconds=elapsed, peak=peak)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                model.clear()
                model.parts = []
                del pred
                if mode == 'smoke' or i%25 == slot == 0:
                    print(i,slot,len(xy),row['final'],elapsed,peak)
    assert sum(counts.values()) == (4 if mode == "smoke" else 250)


if __name__ == '__main__':
    main()
