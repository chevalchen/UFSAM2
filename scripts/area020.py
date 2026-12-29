"""Exploratory size transfer checks. Controls with true_* are diagnostic only."""
from pathlib import Path
import sys,json,numpy as np
from scipy.stats import spearmanr,rankdata

def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:return None
    return round(float(spearmanr(x,y).statistic),5)

def run(root,k,n):
    rows=[]
    for i in range(n):
        with np.load(root/f'{k}{i}.npz') as d:
            rows.extend(zip(d['row'][2:],d['area'],d['ps'],d['true_ps'],d['truth'],
                            d['true_pq'],d['pq'],d['p'].mean(1),d['gr']))
    cat,a,ps,ts,y,tq,pq,m,r=np.array([z for z in rows if z[0]>0 and z[4]>0]).T
    # Remove class effects by demeaning global ranks within class.
    _,idx=np.unique(cat,return_inverse=True)
    def center(v):
        z=rankdata(v)
        return z-(np.bincount(idx,weights=z)/np.bincount(idx))[idx]
    def stats(v):
        x=center(v)
        return dict(rho=corr(v,y),within=round(float(np.corrcoef(x,center(y))[0,1]),5)
                    if np.ptp(x)>0 and np.ptp(center(y))>0 else None,
                    med_abs_logerr=round(float(np.median(abs(np.log(v.clip(1e-6)/y)))),5))
    values=dict(support=a,relative=a/ps,adjusted=a/ps*pq,true_adjusted=a/ts*tq,
                m1=m,range_proxy=r,blend=np.sqrt(a*m),blend_parent=np.sqrt(a/ps*pq*m),
                skip_failed=np.where(ps<=a,m,a/ps*pq))
    return dict(n=len(y),no_parent=int((a==ps).sum()),true_relative_rho=corr(a/ts,y/tq),
                methods={tag:stats(x) for tag,x in values.items()})
if __name__=='__main__':
    result={k:run(Path(sys.argv[1]),k,n) for k,n in zip('ABCH',(500,1000,2000,400)) if k in sys.argv[2]}
    print(json.dumps(result,allow_nan=False))
