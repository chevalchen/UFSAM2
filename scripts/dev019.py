"""Image-disjoint PACO validation. No external results in model selection."""
import json
import sys
import hashlib
from pathlib import Path
from collections import defaultdict
from train019 import BANK, ROOT, restore, example, build, base, torch, np, CACHE, load
from pool019 import pools
from train018 import gf


def dataset(name):
    return json.loads((BANK/f'{name}.json').read_text())


def save(out,key,obj):
    (out/f'{key}.json').write_text(json.dumps(obj,indent=2,allow_nan=False))


def prepare(out):
    images = {}
    for k in ('D0','D2','D3','B','C'):
        ds = dataset(k)
        p = ds['parents']
        images[k] = {v['image']:v['path'] for v in p.values()}
        if k in ('B','C'):
            unique = {}
            for a,b,*cs in ds['rows']:
                for c in cs:
                    if c>=0:
                        pair = (p[str(a)]['image'],p[str(b)]['image'],c)
                        unique.setdefault(pair,[a,b,c])
            save(out,k,list(unique.values()))
            print(k,len(unique),len(set(c for a,b,c in unique)))
    test = {p for f in (ROOT/'exp014_artifacts/c2').glob('paco_part:*.jsonl')
            for line in f.open() for ids in [json.loads(line)['ids']] for p in [ids['query'],*ids['supports']]}
    images['test'] = {int(Path(p).stem):p for p in test}
    assert len(images['test'])==1760
    paths = {v for d in images.values() for v in d.values()}
    sums = {p:hashlib.sha256((gf.DATA/p).read_bytes()).hexdigest() for p in sorted(paths)}
    save(out,'images',sums)
    for k in ('B','C'):
        for j in images:
            if j==k: continue
            assert not set(images[k]) & set(images[j])
            assert not {sums[p] for p in images[k].values()} & {sums[p] for p in images[j].values()},(k,j)


@torch.inference_mode()
def mean_gate(out,t):
    model = restore(t,'D0','F6_0')
    gates = []
    for split in ('train','siblings'):
        for i in range(600):
            x,s,_,_ = load(CACHE,split,i)
            z = model.embed(x.cuda())[0]
            gates.append(1+.9*model.gate(z.mean(0)).tanh())
    torch.save(torch.stack(gates).mean(0),out/'mean.pt')


@torch.inference_mode()
def evaluate(out,t,name,w):
    ds = dataset(name)
    rows = json.loads((out/f'{name}.json').read_text())
    keys = [f'F{f}_{j}' for f in range(1,7) for j in range(3)]
    if name=='C':
        tuned = json.loads((out/'tune.json').read_text())['best']
        keys = list(dict.fromkeys(['F6_0',*tuned[:3]]))
        gates = torch.load(out/'B.pt',weights_only=True,map_location='cuda')
        mean = torch.load(out/'mean.pt',weights_only=True,map_location='cuda')
    model = build()
    nets = {k:restore(t,'D0',k) for k in keys}
    with (out/f'{name}-{w}.jsonl').open('x') as stream:
        for i in range(w,len(rows),8):
            x,s,y = example(model,ds['parents'],rows[i])
            model.extract_sam_feats()
            l = base(x)
            resp = {k:net(x,s,l) for k,net in nets.items()}
            gate = nets['F6_0'].last[0].tolist()
            if name=='C':
                for k,vec in [('mean',mean),('mismatch',gates[i%len(gates)])]:
                    resp[k] = nets['F6_0'](x,s,l,vec[None])
            ids = list(resp)
            stats = {}
            for n in range(0,len(ids),4):
                chunk = ids[n:n+4]
                p = torch.cat([resp[k] for k in chunk])
                gs = [5] if name=='B' or n>0 else [2,3,4,5]
                for g,m,_,scores,_ in pools(model.predictor,p,gs,y.shape[-2:]):
                    assert torch.isfinite(scores).all()
                    inter = (m.bool() & y.bool()).sum((-2,-1))
                    union = (m.bool() | y.bool()).sum((-2,-1))
                    for k,iu in zip(chunk,torch.stack([inter,union],1).tolist()):
                        stats[f'{k}-G{g}'] = iu
            print(json.dumps([i,stats,gate]),file=stream,flush=True)
            model.clear()
            if i//8%40==0: print(name,w,i,torch.cuda.max_memory_allocated())


def collect(out,name):
    rows = json.loads((out/f'{name}.json').read_text())
    entries = sorted(json.loads(line) for w in range(8) for line in (out/f'{name}-{w}.jsonl').open())
    assert [r[0] for r in entries]==list(range(len(rows)))
    stats = defaultdict(dict)
    for i,d,_ in entries:
        c = rows[i][2]
        assert d.keys()==entries[0][1].keys()
        for k,v in d.items():
            stats[k][c] = stats[k].get(c,0)+np.array(v)
    scores = {k:float(np.mean([i/max(u,1) for i,u in d.values()])*100) for k,d in stats.items()}
    result = dict(n=len(entries),classes=len(next(iter(stats.values()))),scores=scores)
    if name=='B':
        torch.save(torch.tensor([r[2] for r in entries]),out/'B.pt')
        result['best'] = [max([f'F{f}_{j}' for j in range(3)],key=lambda k:scores[k+'-G5']) for f in range(1,7)]
        save(out,'tune',result)
    else:
        best = json.loads((out/'tune.json').read_text())['best']
        fb = max(best[:3],key=lambda k:scores[k+'-G5'])
        gb = max([2,3,4],key=lambda g:scores[f'F6_0-G{g}'])
        alt = max([f'{k}-G{g}' for k in best[:3] for g in (2,3,4)],key=scores.get)
        result.update(best=best,fb=fb,gb=gb,alt=alt)
        save(out,'lock',result)
    print(result)


if __name__=='__main__':
    torch.set_num_threads(1)
    out = Path(sys.argv[1])
    t = out.parent/'t1'
    name = sys.argv[2]
    if name=='init':
        prepare(out)
        mean_gate(out,t)
    elif sys.argv[3]=='finish':
        collect(out,name)
    else:
        evaluate(out,t,name,int(sys.argv[3]))
