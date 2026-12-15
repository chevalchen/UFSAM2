"""Matched seed-0 evaluation. Batch two response maps as in EXP-018."""
import json
import time
import sys
from pathlib import Path
from train019 import ROOT, PREV, restore, base, build, F, torch, Head, prior
from full018 import JOBS, SIZE, predict, ahead, batches, episodes, counts, ref
from pool019 import pools, prompts, POOLS

PIN = 'partimagenet:0'
SIZE = dict(SIZE, **{PIN:14256,'fss:0':2400})
JOBS = JOBS+['fss:0']+[f'pin{j:02d}' for j in range(36)]
ARMS = ('D0','D2','D3')
M = 'F6_0'


def design(lock):
    fb,gb = lock['fb'],lock['gb']
    pairs = [('D0',[M,fb],[5,0,1,2,3,4])]
    for a in ARMS[1:]:
        pairs.append((a,[M,fb],list(dict.fromkeys([5,gb,4]))))
    alt,g = lock['alt'].split('-G')
    rest = list(dict.fromkeys([f'F{j}_0' for j in range(8)]+lock['best']+['F1_1']))
    for key in (M,fb):
        rest.remove(key)
    if alt in rest:
        rest.remove(alt)
        rest.insert(0,alt)
    for i in range(0,len(rest),2):
        keys = rest[i:i+2]
        pairs.append(('D0',keys,[5,int(g)] if alt in keys else [5]))
    return pairs


def prepare(model,s,m,q):
    m = F.interpolate(m.cuda(),1024,mode='nearest')
    sm = F.adaptive_avg_pool2d(m,37).flatten(1)
    model.set_reference(s.cuda()[None],m.clone())
    model.set_target(q.cuda())
    x = F.normalize(torch.cat(model.extract_img_feats()).float(),dim=-1)
    model.extract_sam_feats()
    return sm,x


def inputs(key):
    job,idx = key,None
    if key.startswith('pin'):
        job = PIN
        j = int(key[3:])
        idx = range(j*396,(j+1)*396)
    group = 'extra1' if job in (PIN,'fss:0') else 'full1'
    old = [json.loads(l) for l in (PREV/group/f'{job}.jsonl').open()]
    assert len(old)==SIZE[job]
    ref.make_deterministic(0)
    return job,idx if idx is not None else range(len(old)),old,ahead(batches(episodes(job,True,idx)))


@torch.inference_mode()
def evaluate(out,worker,smoke):
    lock = json.loads((out/'lock.json').read_text())
    design_rows = design(lock)
    model = build()
    baseline = Head('M1').cuda().eval()
    baseline.load_state_dict(prior('D0'))
    nets = {(a,k):restore(out.parent/'t1',a,k) for a,keys,_ in design_rows for k in keys}
    for key in JOBS:
        if smoke:
            if key!=JOBS[worker]: continue
        else:
            try:
                (out/f'{key}.claim').touch(exist_ok=False)
            except FileExistsError:
                continue
        print('start',key,worker)
        job,expected,old,iterator = inputs(key)
        start = time.monotonic()
        path = out/(('smoke-' if smoke else '')+key+'.partial')
        with path.open('x') as stream:
            for n,(i,ids,y,q,s,m,gf) in enumerate(iterator):
                assert i==expected[n]==old[i]['i'] and old[i]['ids']==ids
                target = old[i]['scores']
                assert job==PIN or target['GF']==gf
                sm,x = prepare(model,s,m,q)
                logits = base(x)
                truth = y.cuda()
                masks,diag,checks = {},{},[]
                for arm,keys,gs in design_rows:
                    p = torch.cat([nets[arm,k](x,sm,logits) for k in keys])
                    diagnostic = arm=='D0' and keys[0]==M
                    if diagnostic and n==0:
                        orig = baseline(x,sm,logits)[0]
                        assert torch.equal(orig,p[:1])
                        control,values = predict(model,p,y.shape[-2:])
                    for g,h,pick,scores,d in pools(model.predictor,p,gs,y.shape[-2:],truth if diagnostic else None):
                        checks.append(torch.isfinite(scores).all())
                        if diagnostic and n==0 and g==5:
                            assert torch.equal(control,h) and torch.equal(values,scores)
                        for j,k in enumerate(keys):
                            tag = f'{arm}-{k}-G{g}'
                            masks[tag] = h[j:j+1]
                        if diagnostic and g>=2:
                            diag[g] = torch.cat([pick[:1].float(),d[0]])
                results = counts(masks,truth)
                assert torch.stack(checks).all()
                for a in ARMS:
                    assert results[f'{a}-{M}-G5']==target[a+'-0'],(key,i,a,'drift')
                if n==0:
                    for k,v in masks.items():
                        assert results[k]==[t.tolist() for t in ref.Evaluator.classify_prediction(
                            v,{'query_mask':truth},device=truth.device)]
                diagnostics = torch.stack([diag[g] for g in range(2,6)]).tolist()
                print(json.dumps([i,ids['class_id'],results,diagnostics]),file=stream,flush=True)
                model.clear()
                if n%100==0: print(key,n+1,round(time.monotonic()-start,1),torch.cuda.max_memory_allocated())
                if smoke and n==1:
                    iterator.close()
                    break
        if smoke:
            assert n==1
            print('smoke-ok',key)
            return
        assert n+1==len(expected)
        meta = dict(n=n+1,sha=ref.sha(path),elapsed=time.monotonic()-start,worker=worker)
        path.with_suffix('.meta').write_text(json.dumps(meta))
        path.rename(path.with_suffix('.jsonl'))
        del old


if __name__=='__main__':
    torch.set_num_threads(1)
    evaluate(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=='smoke')
