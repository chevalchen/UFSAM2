import numpy as np
import json,sys
from pathlib import Path

v=Path(sys.argv[1])
read=lambda p:json.loads(p.read_text())
old=v.parent.parent/'exp014_artifacts'
history={(a['i'],a['slot']):a for p in (old/'b2').glob('[01].jsonl') for a in map(json.loads,p.open())}
keys=sorted(history)
wp=np.array([history[i,0]['pair'][2]==-1 for i in range(500)])
groups=[wp[:,None]&[True,False],wp[:,None]&[False,True],np.broadcast_to(~wp[:,None],(500,2))]
fixed=read(v.parent/'b1/results.json')['fixed']
hit={(a['i'],a['slot']):a['hits'] for p in old.glob('b1-*.jsonl') for a in map(json.loads,p.open())}
base=np.array([history[k]['single']['iou'] for k in keys]).reshape(500,2)
both=lambda x:x.min(1)>=.5
def flag(pairs):
    m=np.zeros_like(base,bool)
    for i,j in pairs:m[i,j]=True
    return m
missing=flag([k for k in keys if hit[k] and history[k]['best']<.5 and base[k]<.5])&~groups[0]
extra=missing&(np.array([history[k]['best4'] for k in keys]).reshape(500,2)>=.5)
assert missing.sum()==311 and extra.sum()==87


def metrics(x):
    return dict(iou=[100*x[g].mean() for g in groups],both=[int(both(x)[g].sum()) for g in (wp,~wp)],
        changes=[[np.where(g&both(x)&~both(base))[0].tolist(),np.where(g&~both(x)&both(base))[0].tolist()] for g in (wp,~wp)],
        recover=[int((x[flag(fixed['union'])]>=.5).sum()),int(both(x)[fixed['lost']].sum()),int((x[flag(fixed['saved'])]>=.5).sum()),int((x[missing]>=.5).sum()),int((x[extra]>=.5).sum())],
        new=np.argwhere((x<.5)&(base>=.5)).tolist())


def summary(rows,k):
    a=[r[k] for r in rows]
    x=np.array([r['iou'] for r in a]).reshape(500,2)
    delta=x-base
    active=np.array([r['change']>0 for r in a]).reshape(500,2)
    pos=np.array([r['pos'] for r in a],float).reshape(500,2)
    neg=np.array([r['neg'] for r in a],float).reshape(500,2)
    return dict(**metrics(x),op=[int(active.sum()),int((delta>1e-7).sum()),int((delta< -1e-7).sum())],
        net=100*delta.mean(),ms=1000*np.mean([r['seconds'] for r in a]),
        response=[100*np.nanmean((pos-neg[:,::-1])[g]) for g in (wp,~wp)])


def choose(data,names):
    ok=[k for k in names if data[k]['iou'][0]>=61.96 and data[k]['both'][0]>=58]
    return [max(ok or names,key=lambda k:(data[k]['both'][1] if ok else 0,data[k]['iou'][2],-data[k]['ms'])),bool(ok)]


def collect(seed):
    return [r for i in range(500) for r in read(v/f'e{seed}/{i}.json')]


if __name__=='__main__':
    rows=collect(0)
    repair=read(v/'repair.json')
    for a,b in zip(rows,repair):a.update(b)
    result={k:summary(rows,k) for k,r in rows[0].items() if 'iou' in r}
    assert np.allclose(result['B0']['iou'],metrics(base)['iou'])
    for k,r in result.items():print(k,np.round(r['iou'],3),r['both'],r['op'],r['recover'])
    selected=[choose(result,['R1','R2','H3r','H3f']),choose(result,['R3','H2','H4','H5','pair','three','plus','plus3','H6','H63'])]
    print('selected',selected)
    info=dict(results=result,selected=selected)
    oracle={}
    for tag in ('single','plus','multi','probe'):
        a=[r['oracle_'+tag] for r in rows]
        oracle[tag]={k:metrics(np.array([r[k] for r in a]).reshape(500,2)) for k in ('pre','best','greedy') if k in a[0]}
        oracle[tag]['empty']=sum(not r['edges'] for r in a)
        oracle[tag]['trim']=sum(r['full']>len(r['edges']) for r in a)
        oracle[tag]['opportunity']=int(sum(r['best']>b+1e-7 for r,b in zip(a,base.ravel())))
        for kind in ['root','local','overlap','small','medium','large']:
            def match(edge):
                return edge[2]==kind or ('small' if edge[4]<2683 else 'medium' if edge[4]<26833 else 'large')==kind
            pool=[[e for e in r['edges'] if match(e)] for r in a]
            oracle[tag][kind]=[sum(map(len,pool)),sum(any(e[-1]>1e-7 for e in p) for p in pool),
                               sum(any(e[-1]>0 and b<.5<=b+e[-1]+1e-8 for e in p) for p,b in zip(pool,base.ravel()))]
        if tag=='single':
            for k in ['H5','pair']:oracle[tag][k]=np.sum([r[k] for r in a if k in r],0).tolist()
    for k in ['R1','R2']:
        diag=np.array([r[k+'diag'] for r in rows])
        oracle[k]=dict(noedge=int((diag[:,1]==0).sum()),mean=diag[:,0].mean(),best=metrics(diag[:,2].reshape(500,2)),free=metrics(diag[:,3].reshape(500,2)))
    info['oracle']=oracle
    if 'verify' in sys.argv:
        original=list(map(json.loads,(v/'val.jsonl').open()))
        assert len(original)==1000
        for idx,(a,b) in enumerate(zip(original,rows)):
            assert (a['i'],a['slot'])==keys[idx] and abs(a['final']-b['H3r']['iou'])<1e-7
            assert [(e['child'],e['parent']) for e in a['edits']]==[tuple(e[:2]) for e in b['oracle_probe']['edges']]
            assert a['action']==(-1 if not b['H3r']['trace'] else next(t for t,e in enumerate(a['edits']) if e['child']==b['H3r']['trace'][0][0]))
    (v/'results.json').write_text(json.dumps(info))
