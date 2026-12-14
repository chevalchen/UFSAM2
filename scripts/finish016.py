"""Verify and assemble EXP-016 shards. Run only after all workers exit successfully."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from transfer_report016 import report


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assemble(run, dest):
    shards=run/'shards'
    root=run.parents[1]
    pilot=run.parent/'transfer1'
    old=root/'exp014_artifacts/c2'
    pin=root/'exp007_artifacts/partimagenet_small_native_v3/episodes-1.jsonl'
    pin_ids=list(map(json.loads,pin.read_text().splitlines()))
    c2=json.loads((Path(__file__).resolve().parents[1]/'experiments/EXP-014-class-metrics.json').read_text())
    assert len(c2)==9 and len(pin_ids)==14256
    assert not list(shards.glob('*.partial')) and len(list(shards.glob('*.jsonl')))==45
    dest.mkdir()
    meta=[]
    comparisons={}
    for job in sorted([*c2,'partimagenet:0']):
        name,fold=job.split(':')
        probe={r['i']:r for r in map(json.loads,(pilot/f'{job}.jsonl').read_text().splitlines())}
        keys=[job]
        if name=='partimagenet':
            keys=[f'pin-{j:02d}' for j in range(36)]
            expected=pin_ids
        else:
            baseline=old/f'{job}.jsonl'
            assert sha(baseline)==c2[job]['output_sha']
            expected=list(map(json.loads,baseline.read_text().splitlines()))
        counts={}
        index=0
        with (dest/f'{job}.jsonl').open('x') as f:
            for key in keys:
                source=shards/f'{key}.jsonl'
                info=json.loads((shards/f'{key}.meta').read_text())
                assert info['job']==key and sha(source)==info['sha']
                meta.append(info)
                start=index
                for line in source.read_text().splitlines():
                    r=json.loads(line)
                    assert r['i']==index
                    ids=r['ids']
                    scores=r['scores']
                    ref=expected[index]
                    if name=='partimagenet':
                        assert ids==dict(ref,class_id=ref['category'])
                    else:
                        assert ids==ref['ids'] and scores['GF']==[ref['inter'],ref['union']]
                    if index in probe: assert r==probe.pop(index)
                    print(line,file=f)
                    # Independent integer reduction, grouped by the episode class id.
                    d=counts.setdefault(ids['class_id'],{})
                    for k,v in scores.items():
                        arr=np.asarray(v).reshape(2,2)
                        assert np.equal(arr,arr.astype(np.int64)).all()
                        d[k]=d.get(k,0)+arr.astype(np.int64)
                    index+=1
                assert index-start==info['n']
        assert index==len(expected) and not probe
        labels=sorted(counts)
        if name=='paco_part':
            assert labels==list(range(len(c2[job]['classes'])))
            original=c2[job]['classes']
        else:
            original=labels
            if name!='partimagenet': assert set(labels)==set(c2[job]['classes'])
        comparisons[job]=dict(classes=original,n=index)
        for k in counts[labels[0]]:
            a=np.stack([counts[c][k] for c in labels])
            iou=a[:,0,1]/np.maximum(a[:,1,1],1)*100
            total=a.sum(0)
            comparisons[job][k]=dict(miou=float(iou.mean()),fb=float((total[0]/np.maximum(1,total[1])).mean()*100),
                                     iou=iou.round(6).tolist(),sums=a.tolist())
    assert sum(m['n'] for m in meta)==35115 and sum(m['pilot'] for m in meta)==640
    files=sorted(dest.glob('*.jsonl'))
    (dest/'outputs.sha256').write_text(''.join(f'{sha(p)}  {p}\n' for p in files))
    (dest/'done').touch()
    summary=report(dest,True)
    for name,result in summary.items():
        modes=list(result['means'])
        result['fold_order']=modes
        for j,t in enumerate(result['folds']):
            job=f'{name}:{j}'
            c=comparisons[job]
            for metric in ('miou','fb'):
                np.testing.assert_allclose(t[metric],[c[k][metric] for k in modes],rtol=0,atol=1e-8)
                if job in c2:
                    assert abs(c['GF'][metric]-c2[job][metric])<.002,(job,metric,c['GF'][metric],c2[job][metric])
                t[metric]=dict(zip(modes,np.round(t[metric],5).tolist()))
            t['sample_mean']=dict(zip(modes,t['sample_mean']))
    (dest/'classes.json').write_text(json.dumps(comparisons))
    (dest/'jobs.json').write_text(json.dumps(meta))
    with (run/'gpu.csv').open() as f:
        rows=list(csv.reader(f))[1:]
    gpu={}
    for i in (0,1):
        samples=[[float(v.split()[0]) for v in r[2:4]] for r in rows if len(r)==5 and int(r[1])==i]
        if samples:
            gpu[i]=dict(samples=len(samples),mean_pct=round(np.mean(samples,axis=0)[0],2),
                        peak_mib=max(samples,key=lambda v:v[1])[1])
    info=dict(run=run.name,sha=(run/'manifest').read_text().splitlines()[0],
              start=rows[0][0],last_sample=rows[-1][0],gpu=gpu,
              manifest=sha(run/'manifest'),files=sha(dest/'outputs.sha256'),
              classes=sha(dest/'classes.json'),jobs=sha(dest/'jobs.json'),
              verified=35115,pilot=640)
    (dest/'summary.json').write_text(json.dumps(dict(info=info,results=summary),indent=2))
    print(info)
    for name,r in summary.items(): print(name,r['miou'],r['fb'])
    (dest/'verified').touch()


if __name__=='__main__':
    assemble(*(Path(p).resolve() for p in sys.argv[1:3]))
