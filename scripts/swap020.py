"""Post hoc controlled group interventions on V2. No fitting on dev splits."""
import sys,json
from pathlib import Path
import numpy as np,torch
from torch import nn
from v2020 import read,feats,grid,take,mismatches,paired,native

root=Path(sys.argv[1])
torch.set_num_threads(1)
models=torch.load(root/'weights.pt',map_location='cpu',weights_only=True)
@torch.no_grad()
def run(k):
    d=read(k)
    wrong=mismatches(d)
    ix=d['cat']!=-1
    c=d['cat'][ix]
    scores=d['val'][:,0,:,0]
    y=d['val'][:,0,:,3]
    l,r=grid('mix')
    report={}
    for arm in ['joint','area','support']:
        state,m,s=models['mix',arm]
        net=nn.Sequential(nn.Linear(43,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,100))
        net.load_state_dict(state)
        net.eval()
        raw=feats(d,arm)
        def pick(z):
            j=net(((torch.tensor(z)-m)/s).clip(-6,6)).argmax(1).numpy()
            return np.where(take(scores,l[j])>=take(scores,r[j]),l[j],r[j])
        orig=pick(raw)
        with np.load(root/f'picks-{k}.npz') as prior:
            np.testing.assert_array_equal(orig,prior['mix_'+arm][0])
        pred=take(y,orig)
        tests={'size':[14],'geo':[14,15,17],'query_parent':[16]}
        if arm=='joint':tests.update(curve=list(range(33,43)),semantic=list(range(18,33)))
        if arm=='support':tests={'size':[14]}
        rng=np.random.default_rng(0)
        variants={'nearest':wrong,'random':rng.permutation(len(ix))}
        if k in 'AB':variants['flip']=np.arange(len(ix))^1
        for name,ids in variants.items():
            for test,cols in tests.items():
                x=raw.copy()
                x[:,cols]=raw[ids][:,cols]
                j=pick(x)
                other=take(y,j)
                z=dict(correct_minus_changed=paired((pred-other)[ix],c,True),changed=int((orig!=j).sum()))
                if k in 'AB':
                    a=ix[::2]
                    ok=(other.reshape(-1,2)>=.5).all(1)
                    z.update(swap=int(ok[a].sum()),wp=int(ok[~a].sum()))
                report[f'{arm}_{name}_{test}']=z
    return report
data={k:run(k) for k in 'ABCH'}
(Path(sys.argv[2])/'swap.json').write_text(json.dumps(data,indent=1,allow_nan=False))
print('done')
