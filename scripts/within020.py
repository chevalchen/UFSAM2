"""Check whether small image pools and reverse pairs explain negative residual association."""
import json,sys
from pathlib import Path
import numpy as np
from area020 import corr,rankdata
from report020 import BANK

def main(k,root):
    ds=json.loads((BANK/f'{k}.json').read_text())
    rows=[]
    for i,row in enumerate(ds['rows']):
        with np.load(root/f'{k}{i}.npz') as d:
            s,q=[ds['parents'][str(a)]['image'] for a in row[:2]]
            for j,c in enumerate(row[2:]):
                if c>=0 and d['truth'][j]>0:
                    rows.append((c,s,q,d['area'][j],d['truth'][j],d['p'][j].mean(),d['ps'][j],d['pq'][j]))
    c,s,q,a,y,m,ps,pq=np.array(rows).T
    paths=set(zip(c,s,q))
    rev=np.array([(x,z,w) in paths for x,w,z in zip(c,s,q)])
    sizes={t:len(set(s[c==t])|set(q[c==t])) for t in set(c)}
    n=np.array([sizes[t] for t in c])
    ans={}
    _,idx=np.unique(np.stack([c,s,q],axis=1),axis=0,return_index=True)
    for key,ix in [('all',c>=0),('two_images',n==2),('five_plus',n>=5),
                   ('no_reverse',~rev),('unique',idx),('unique_five_plus',idx[n[idx]>=5])]:
        x=c[ix]
        if len(x)<2: continue
        _,code=np.unique(x,return_inverse=True)
        def center(v):
            z=rankdata(v[ix])
            return z-(np.bincount(code,weights=z)/np.bincount(code))[code]
        def partial(v):
            t,b=center(v),center(y)
            return round(float(np.corrcoef(t,b)[0,1]),5) if np.ptp(t)>0 and np.ptp(b)>0 else None
        ans[key]=dict(n=len(x),classes=len(set(x)),reversed=int(rev[ix].sum()),rho=corr(a[ix],y[ix]),
                      within=partial(a),m1=partial(m),adjusted=partial(a/ps*pq))
    return ans

if __name__=='__main__':
    print(json.dumps({k:main(k,Path(sys.argv[1])) for k in sys.argv[2]},allow_nan=False))
