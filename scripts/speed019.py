"""Single-stream inference timing on 550 fixed episodes with no sharing across variants."""
from full019 import inputs, prepare, torch, restore, Path, build, prompts, base, M, json, sys
from pool019 import decode, rank, F
import numpy as np
import time


@torch.inference_mode()
def bench(out,v2=False):
    model = build()
    if v2:
        from v2019 import network
        nets = {k:network(out,k) for k in (M,'F7_0')}
        cases = [(k,g) for k in nets for g in (5,7,6)]
    else:
        lock = json.loads((out/'lock.json').read_text())
        fb,gb = lock['fb'],lock['gb']
        nets = {k:restore(out.parent/'t1','D0',k) for k in [M,fb]}
        cases = [(fb,gb),(M,gb),(fb,5),(M,5)]
    job,_,_,stream = inputs('pascal_part:0')
    results = {f'{k}-G{g}':[] for k,g in cases}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for n,(_,_,y,q,s,m,_) in enumerate(stream):
        if n==550: break
        offset = n%len(cases)
        for k,g in cases[offset:]+cases[:offset]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            events[0].record()
            sm,x = prepare(model,s,m,q)
            events[1].record()
            p = nets[k](x,sm,base(x) if v2 or k==M else None)
            events[2].record()
            tasks = list(prompts(p,[g]))
            events[3].record()
            raw,scores = [],[]
            for _,ids,lab,prior in tasks:
                grid = decode(model.predictor,ids,lab,prior,raw)
                scores.append(rank(grid,p)[0])
            pick = torch.cat(scores,1).argmax(1)
            chosen = torch.cat(raw,1)[torch.arange(1,device='cuda'),pick]
            pred = F.interpolate(chosen[:,None].float(),y.shape[-2:],mode='nearest')
            events[4].record()
            torch.cuda.synchronize()
            total = (time.perf_counter()-start)*1000
            if n>=50:
                results[f'{k}-G{g}'].append([total]+[a.elapsed_time(b) for a,b in zip(events,events[1:])]+
                    [torch.cuda.max_memory_allocated()/2**20])
            model.clear()
            del x,sm,p,grid,chosen,pred,raw,scores,tasks,ids,lab,prior
        if n%50==0: print(n)
    summary = {}
    for k,rows in results.items():
        assert len(rows)==500
        t = np.array(rows)
        summary[k] = dict(zip(['wall','encoder','match','prompt','decode_rank'],
                              np.percentile(t[:,:5],[50,95],axis=0).T.tolist()))
        summary[k]['peak_mib'] = t[:,5].max()
    print(summary)
    (out/'timing.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    bench(Path(sys.argv[1]),sys.argv[2:]==['v2'])
