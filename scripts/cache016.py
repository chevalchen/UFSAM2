"""Build one CPU tensor store from EXP-015 raw and EXP-012 sibling tasks."""
import hashlib
import json
import sys
from pathlib import Path

from cache015 import ROOT, ART, datasets, images, base, build, torch, F, np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pool(x):
    return F.adaptive_avg_pool2d(torch.stack(x)[:, None].float(), 37).flatten(1).cpu()


def inputs(out):
    val, train = datasets()
    siblings = json.loads((ROOT/'pilot_v1/train.json').read_text())
    siblings['pairs'] = [p for p in siblings['pairs'] if p[2] != -1]
    ids = images(train) | images(siblings)
    assert not ids & images(val)
    overlaps = {}
    for path in sorted((ART/'c2').glob('paco_part:*.jsonl')):
        rows = [json.loads(line)['ids'] for line in path.open()]
        assert len(rows) == 2500
        overlaps[path.stem] = [sum(int(Path(p).stem) in ids for p in paths)
                               for paths in ([r['query'] for r in rows], [r['supports'][0] for r in rows])]
    audit = dict(train_images=len(ids), dev_images=len(images(val)), paco=overlaps,
                 pairs={k:d['pairs'] for k,d in zip(('val','train','siblings'),(val,train,siblings))})
    (out/'inputs.json').write_text(json.dumps(audit))
    assert len(overlaps)==4 and not any(map(sum,overlaps.values())), overlaps
    assert [len(d['pairs']) for d in (val,train,siblings)] == [500,600,600]
    return val,train,siblings


@torch.no_grad()
def main(out):
    store = out/'data'
    store.mkdir()
    old = ROOT.parent/'exp015_artifacts'
    hashes = {p:h for h,p in (line.split() for line in (old/'raw.sha256').read_text().splitlines())}
    model = build()
    for split,ds in zip(('val','train','siblings'),inputs(out)):
        for i,(s,q,a,b) in enumerate(ds['pairs']):
            ref, src = base.frame(ds['parents'][str(s)],(a,b,-1),1024)
            sm = pool(src)
            if split != 'siblings':
                path = old/f'raw/{split}-{i}.npz'
                assert sha(path) == hashes[str(path.relative_to(old))]
                with np.load(path) as d:
                    x = torch.from_numpy(d['features']).float()
                    masks = [torch.from_numpy(d[k]) for k in ('0gt','1gt','parent')]
                    torch.testing.assert_close(sm[:2],torch.from_numpy(np.stack([d['0support'],d['1support']])).flatten(1))
                    if split=='val':
                        assert all(d[str(j)+'iou'].size==1 for j in range(2))
            else:
                query,masks = base.frame(ds['parents'][str(q)],(a,b,-1),518)
                model.set_reference(ref.cuda()[None,None],src[0].clone()[None,None])
                model.set_target(query.cuda()[None])
                x = torch.cat(model.extract_img_feats()).float().cpu()
                model.clear()
            assert x.shape==(2,1369,1024) and torch.isfinite(x).all()
            y = pool(masks)
            hit = torch.stack(masks)[:,7::14,7::14].flatten(1).float().cpu()
            torch.save((F.normalize(x,dim=-1),sm,y,hit),store/f'{split}-{i}.pt')
            if i%100==0: print(split,i,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
