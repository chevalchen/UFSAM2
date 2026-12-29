"""Offline control comparison. Choice functions receive no query labels."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

BANK=Path('/data6/chensq/UFSAM2/exp018_artifacts/a1')
GRID=np.arange(1,11)/10
G=np.tile(GRID,2)
FOUR=np.isin(np.tile(np.arange(10),2),[0,3,6,9])
def controls(raw,pr,sem,areas,support,a,ps,pq,gr,wrong):
    def best(v,mask=True):
        return np.where(mask,v,-np.inf).argmax(1)
    def at(g):
        idx=np.abs(GRID-np.asarray(g).reshape(-1,1)).argmin(1)
        return best(pr,np.arange(20)%10==idx[:,None])
    def distance(v):
        return np.abs(np.log((areas+1e-5)/(v[:,None]+1e-5)))
    sratio=np.clip(a/np.maximum(ps,1e-6),0,1)
    predicted=pq*sratio
    geo=-distance(predicted)
    curve=np.tile(support,(1,2))
    sim=sem+curve
    def standard(x):
        return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(.02)
    # Agreement of predicted-parent extent with M1 mass, and support identifiability.
    cg=np.exp(-np.abs(np.log((predicted+1e-5)/(raw+1e-5))))[:,None]
    def fuse(z,w):
        return best(w*standard(z)+(1-w)*standard(geo)+1e-4*pr)
    ratio=np.round(sratio,1).clip(.1,1)
    gr=np.round(gr,1)
    mix=np.where(abs(gr-ratio)<.1,np.round(.1*gr+.9*ratio,1),ratio)
    def transfer(z):
        v=sem+z
        w=np.ptp(z,axis=1)[:,None]
        return fuse(v,(w+.05)/(w+cg+.1))
    return dict(fixed=at(.5),area=at(a),sqrt_area=at(np.sqrt(a)),
                parent=at(sratio),graco_proxy=at(gr),graco_mix=at(mix),
                extent=best(geo+1e-4*pr),copy_area=best(-distance(a)+1e-4*pr),
                inversion=at(GRID[support.argmax(1)]),wrong_inv=at(GRID[support[wrong].argmax(1)]),
                dino=best(sem),semantic=best(sim),equal=fuse(sim,.5),
                reliable=transfer(curve),wrong=transfer(curve[wrong]),
                dice=best(pr),dice4=best(pr,FOUR),point=best(pr,G.size//2>np.arange(20)),
                dense=best(pr,np.arange(20)>=10))

def load(out,prior,k,limit=None):
    ds=json.loads((BANK/f'{k}.json').read_text())
    rows=ds['rows'][:limit]
    items=[]
    for i,row in enumerate(rows):
        if k=='D3' and i in (134,745,957,1660,2365,2395):
            continue
        with np.load(out/f'{k}{i}.npz') as u,np.load(prior/f'{k}{i}.npz') as d:
            assert row==u['row'].tolist()==d['row'].tolist()
            items.append(dict(**{key:d[key] for key in ('hit','truth','true_ps','true_pq','area','ps','pq','gr','native','score')},
                      mass=d['p'].mean(1),p=d['p'],sem=d['sem'],
                      val=u['val'].swapaxes(0,1),support=u['support'].swapaxes(0,1),
                      cat=row[2:],pair=[f'{row[0]}-{row[1]}']*len(row[2:]),
                      src=[ds['parents'][str(row[0])]['image']]*len(row[2:])))
    return {key:np.concatenate([z[key] for z in items]) for key in items[0]}

def mismatches(d):
    # Nearest in log-area from a different support image, deterministic.
    a=np.log(d['area']+1e-6)
    idx=[]
    for i in range(len(a)):
        dist=np.where(d['src']!=d['src'][i],abs(a-a[i]),np.inf)
        assert np.isfinite(dist.min())
        idx.append(dist.argmin())
    return np.array(idx)

def evaluate(d,t,wrong):
    j=np.arange(len(wrong))
    pr,sem,areas,y=d['val'][:,t].transpose(2,0,1)
    curve=d['support'][:,t]
    choices=controls(d['mass'],pr,sem,areas,curve,d['area'],d['ps'],d['pq'],d['gr'],wrong)
    results={k:y[j,idx] for k,idx in choices.items()}
    for k,keep in [('G7',True),('token0',np.arange(8)%4==0),('multi',np.arange(8)%4!=0)]:
        idx=np.where(keep,d['score'],-np.inf).argmax(1)
        results[k]=d['native'][j,idx]
    # Only below this line do diagnostic policies consult parent labels or query IoUs.
    gt_ratio=d['area']/d['true_ps'].clip(1e-6)
    idx=np.abs(GRID-gt_ratio[:,None]).argmin(1)
    results['diag_parent']=y[j,np.where(np.arange(20)%10==idx[:,None],pr,-np.inf).argmax(1)]
    target=d['true_pq']*gt_ratio
    results['diag_extent']=y[j,np.abs(np.log((areas+1e-5)/(target[:,None]+1e-5))).argmin(1)]
    results.update(O_native=d['native'].max(1),O_point=y[:,:10].max(1),O_dense=y[:,10:].max(1),
                   O_four=y[:,FOUR].max(1),O_ten=y.max(1),O_union=np.maximum(d['native'].max(1),y.max(1)))
    return results,curve.argmax(1),y.reshape(len(y),2,10).max(1).argmax(1)

def correlation(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0:
        return None
    return float(spearmanr(a,b).statistic)

def paired(z,unit,macro):
    rng=np.random.default_rng(20)
    _,code=np.unique(unit,return_inverse=True)
    sums=np.bincount(code,weights=z)
    counts=np.bincount(code)
    if macro:
        sums=sums/counts
        counts=np.ones_like(counts)
    idx=rng.integers(len(counts),size=(2000,len(counts)))
    draws=sums[idx].sum(1)/counts[idx].sum(1)
    return [float(100*x) for x in [sums.sum()/counts.sum(),*np.quantile(draws,[.025,.975])]]

def report(d,t,wrong):
    r,gs,gq=evaluate(d,t,wrong)
    out={}
    cat=d['cat']
    for key,keep in [('part',cat!=-1),('whole',cat==-1)]:
        if not keep.any(): continue
        c=cat[keep]
        hit=d['hit'][keep]
        orig=r['G7'][keep]>=.5
        fail=hit & (r['O_native'][keep]<.5)
        curves=d['support'][keep,t]
        q=d['val'][keep,t,:,-1]
        row=dict(n=len(c),classes=len(np.unique(c)),hit=int(hit.sum()),missing=int(fail.sum()),
                 area_rho=correlation(d['area'][keep],d['truth'][keep]),
                 parent_rho=correlation((d['area']/d['true_ps'].clip(1e-6))[keep],
                                       (d['truth']/d['true_pq'].clip(1e-6))[keep]),
                 g_rho=correlation(gs[keep],gq[keep]),support_span=float(np.ptp(curves,axis=1).mean()),
                 support_flat=int((np.ptp(curves,axis=1)<.01).sum()),
                 zero_query=int((q.max(1)==0).sum()),
                 controls={},delta={})
        for method,v in r.items():
            z=v[keep]
            good=z>=.5
            row['controls'][method]=dict(mean=float(100*z.mean()),
                macro=float(100*np.mean([z[c==a].mean() for a in np.unique(c)])),
                success=int(good.sum()),rescued=int((fail&good).sum()),
                lost=int((orig&~good).sum()),added=int((~orig&good).sum()))
        for a,b in [('reliable','fixed'),('reliable','area'),('reliable','wrong'),
                    ('reliable','dice'),('reliable','G7'),('semantic','area'),('semantic','fixed'),
                    ('inversion','wrong_inv'),('extent','copy_area'),('O_ten','O_native'),
                    ('O_four','O_native'),('dino','dice')]:
            row['delta'][a+'-'+b]=paired((r[a]-r[b])[keep],c,True)
        out[key]=row
    if (cat==-1).any():
        whole=cat[::2]==-1
        assert (cat[1::2]!=-1).all() and np.array_equal(d['pair'][::2],d['pair'][1::2])
        for name,m in [('whole_part',whole),('swap',~whole)]:
            if not m.any(): continue
            successes={k:(v.reshape(-1,2)[m]>=.5).all(1) for k,v in r.items()}
            old=successes['G7']
            hit=d['hit'].reshape(-1,2)[m].all(1)
            miss=hit&~successes['O_native']
            out[name]=dict(n=int(m.sum()),both_hit=int(hit.sum()),missing=int(miss.sum()),controls={
                k:dict(success=int(v.sum()),rescued=int((v&miss).sum()),lost=int((old&~v).sum()),
                       added=int((~old&v).sum()),delta=paired(v.astype(float)-old,d['pair'][::2][m],False))
                for k,v in successes.items()})
    return out

def main(out,prior):
    results={}
    for k,n in zip('ABCH',[1000,2000,2000,400]):
        d=load(out/'data',prior/'data',k)
        assert len(d['hit'])==n
        wrong=mismatches(d)
        np.save(out/f'wrong-{k}.npy',wrong)
        results[k]={str(thr):report(d,t,wrong) for t,thr in enumerate([-1,0])}
        print(k,n,results[k]['-1']['part']['controls']['G7'])
    (out/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__=='__main__':
    out,prior=map(Path,sys.argv[1:3])
    if len(sys.argv)>3:
        pieces=[load(out/'smoke',prior/'smoke',k,1) for k in 'ABCH']
        for batch in (pieces[:2],pieces[2:]):
            d={k:np.concatenate([v[k] for v in batch]) for k in batch[0]}
            for t in (0,1):
                result=report(d,t,mismatches(d))
                json.dumps(result,allow_nan=False)
        print('report smoke passed')
    else:
        main(out,prior)
