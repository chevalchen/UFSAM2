import time,json,sys
from pathlib import Path
from sgra015 import *
from dev015 import train
from eval015v2 import stats
from regions015 import oracle


def bypass(d):
    active=torch.zeros(len(d['x']),dtype=torch.bool)
    active[d['edge'].flatten()]=True
    return ~active


def fixed(d,net=None,ind=False):
    if not d['ok'] or not len(d['x']):return d['z']>=0
    p=net(d,ind)[0] if net else propagate((d['x'][:,3]/.07).sigmoid(),d['edge'],d['frac'],d['cos'])
    return render(d['z'],(p>=.5)|bypass(d)).bool()


def constrained(d,gt):
    z=d['z'].numpy()
    b=render(d['z'],bypass(d)).numpy()
    v=(z>=0)&~b
    idx=z[v]
    a=np.bincount(idx)
    t=np.bincount(idx,weights=gt[v],minlength=len(a))
    order=np.argsort(-t/np.maximum(a,1))
    return float(((np.r_[0,t[order].cumsum()]+(b&gt).sum())/np.maximum(1,np.r_[0,(a-t)[order].cumsum()]+(b|gt).sum())).max())


if __name__=='__main__':
    v=Path(sys.argv[1])
    torch.set_num_threads(1)
    # Preserve V1 M2 supervision, hard bypass only at decision time.
    train(v,v,'M2',True)
    net,record=train(v,v,'M2',False)
    rows=[]
    with torch.no_grad():
        for i in range(500):
            with np.load(v/f'regions/val-{i}.npz') as a:
                for j in '01':
                    gt,other=a[j+'gt'],a[str(1-int(j))+'gt']
                    r={}
                    for prefix,k in [('a','R1'),('','R2')]:
                        d=tensors(a,prefix+j)
                        z=d['z'].numpy()
                        r[k+'diag']=[len(d['x']),d['edge'].shape[1],constrained(d,gt),float(a[prefix+j+'oracle'][1])]
                        for name in ([k] if prefix else [k,'R3','R3ind']):
                            t=time.monotonic()
                            p=fixed(d,net if name.startswith('R3') else None,name=='R3ind').numpy()
                            r[name]=stats(p,z>=0,gt,other,[],time.monotonic()-t)
                    rows.append(r)
    (v/'repair.json').write_text(json.dumps(rows))
