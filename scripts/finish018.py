"""Verify formal folds and assess development rankings at the strategy level."""
from full018 import ARMS,KEYS,JOBS,SIZE,ref,json,Path,sys
from scipy.stats import rankdata
import numpy as np


def verify(out,job,old,models=KEYS,sizes=SIZE):
    path=out/f"{job}.jsonl"
    meta=json.loads((out/f"{job}.meta").read_text())
    assert meta["sha"]==ref.sha(path) and meta["n"]==sizes[job]
    history=old/f"{job}.jsonl"
    keys=["GF"]+models
    totals={}
    with path.open() as f,history.open() as g:
        for i,(a,b) in enumerate(zip(f,g,strict=True)):
            r,h=json.loads(a),json.loads(b)
            assert i==r["i"]==h["i"] and r["ids"]==h["ids"]
            assert r["scores"]["GF"]==h["scores"]["GF"]
            assert r["scores"]["D0-0"]==h["scores"]["M1Mix"]
            z=np.array([r["scores"][k] for k in keys]).reshape(len(keys),2,2)
            assert np.isfinite(z).all() and (z>=0).all() and (z[:,0]<=z[:,1]).all()
            c=r["ids"]["class_id"]
            totals[c]=totals.get(c,0)+z.astype(np.int64)
    assert i+1==sizes[job]
    x=np.stack([totals[k] for k in sorted(totals)])
    scores=(x[:,:,0,1]/np.maximum(1,x[:,:,1,1])).mean(0)*100
    y=x.sum(0)
    fb=(y[:,0]/np.maximum(1,y[:,1])).mean(1)*100
    return dict(n=i+1,miou=dict(zip(keys,scores)),fb=dict(zip(keys,fb)))


def compare(dev,ext):
    def rho(a,b):
        x,y=rankdata(a),rankdata(b)
        if not np.ptp(x) or not np.ptp(y): return None
        return float(np.corrcoef(x,y)[0,1])
    a,b=dev.mean(1),ext.mean(1)
    i,j=np.triu_indices(len(a),1)
    def sign(x):
        return np.where(abs(x)<1e-10,0,np.sign(x))
    agreement=sign(a[i]-a[j])*sign(b[i]-b[j])
    return dict(rho=rho(a,b),agreement=int((agreement>0).sum()),non_ties=int((agreement!=0).sum()),
                vs_D0=[sign(v[1:]-v[0]).tolist() for v in (a,b)],
                per_seed=[rho(d,e) for d,e in zip(dev.T,ext.T)],
                omit=[rho(np.delete(a,k),np.delete(b,k)) for k in range(len(a))])


def summarize(out):
    old=out.parent.parent/"exp016_artifacts/full1/final"
    hist=json.loads((old/"summary.json").read_text())["results"]
    dev=json.loads((out.parent/"v1/summary.json").read_text())["results"]
    folds={job:verify(out,job,old) for job in JOBS}
    result=dict(folds=folds,arms=ARMS,external={},diagnostics={})
    for ds in ("pascal_part","paco_part"):
        summary=result["external"][ds]={}
        for metric in ("miou","fb"):
            def avg(k):
                return np.mean([folds[f"{ds}:{i}"][metric][k] for i in range(4)])
            for i in range(4):
                for k,refkey in [("GF","GF"),("D0-0","M1Mix")]:
                    assert abs(folds[f"{ds}:{i}"][metric][k]-hist[ds]["folds"][i][metric][refkey])<1e-4
            vals=np.array([avg(k) for k in KEYS]).reshape(len(ARMS),3)
            stats=summary[metric]={"GF":avg("GF")}
            for a,v in zip(ARMS,vals):
                stats[a]=dict(seeds=v.tolist(),mean=v.mean(),sd=v.std(ddof=1),
                              delta=(v-vals[0]).tolist(),mean_delta=(v-vals[0]).mean())
            if metric=="miou": ext=vals
        diag=result["diagnostics"][ds]={}
        for group,metrics in [("A_swap","hit reachable success"),("B_swap","hit reachable success"),
                              ("A_whole","success"),("B_whole","success"),
                              ("C_part","part_macro parent_macro"),("H_part","part_macro")]:
            for m in metrics.split():
                arms=ARMS[:4] if group=="H_part" else ARMS
                x=np.array([[r[m] for r in dev[group][a]] for a in arms])
                diag[group+"_"+m]=compare(x,ext[:len(arms)])
    (out/"summary.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    print(result["external"])


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
