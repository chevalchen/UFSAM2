"""Decode each distinct top-ranked patch once per query with frozen SAM2."""
import json
import sys
from pathlib import Path

from cache015 import base, build, datasets, torch, np, grid, score


@torch.inference_mode()
def main(out):
    ds,_ = datasets()
    model = build()
    runs = {f'{m}-{seed}':np.array([row[m] for row in rows])[:,:,4].astype(int)
            for seed in range(3)
            for rows in [json.loads((out/f'dev-{seed}.json').read_text())]
            for m in rows[0] if seed==0 or not m.startswith('P')}
    with (out/'decode.jsonl').open('x') as f:
        for i,(_,q,a,b) in enumerate(ds['pairs']):
            query,targets = base.frame(ds['parents'][str(q)],(a,b),518)
            model.set_target(query.cuda()[None])
            features = model.extract_sam_feats()
            ids,inverse = np.unique(np.stack([v[i] for v in runs.values()]).ravel(),return_inverse=True)
            points = np.stack([ids%37,ids//37],axis=-1)*14+7
            coords = np.rint(points*1024/518).astype(int)
            masks = torch.cat(model.generate_sam_masks(features,coords,np.ones(len(ids),np.int32)))
            m = grid(masks)[:,0]
            iou = torch.stack([score(m,t.bool()) for t in targets],1).cpu().numpy()
            vals = iou[inverse.reshape(-1,2),np.arange(2)]
            print(json.dumps(dict(zip(runs,vals.tolist()))),file=f,flush=True)
            model.clear()
            if i%100==0: print('decode',i,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
