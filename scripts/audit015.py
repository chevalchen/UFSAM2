"""Matched M2 counterfactual with no training or selection."""
from pathlib import Path
import json,sys
from sgra015 import *


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    net=Head('M2')
    net.load_state_dict(torch.load(root/'b1/M2.pt',map_location='cpu',weights_only=True))
    rows=[]
    for i in range(500):
        with np.load(root/f'regions/val-{i}.npz') as ar:
            for j in '01':
                d=tensors(ar,j)
                z=d['z']
                area=torch.bincount(z.flatten().long()+1)[1:]
                p=predict(d,'M2',{'M2':net})
                other=predict(d,'M2-ind',{'M2':net})
                a,_,joint=net(d)
                b=net(d,True)[0]
                x,y=joint[:,2]+joint[:,3],joint[:,1]+joint[:,3]
                change=(joint[:,1]+joint[:,2]-x*(1-y)-(1-x)*y).abs()
                rows.append([int((z>=0).sum()),int(p.sum()),int((p!=other).sum()),len(change),
                             float(change.sum()),len(a),float((a-b).abs().sum()),int(area[d['edge'].flatten().unique()].sum()),
                             int((p!=(z>=0)).any()),int((z>=0).any() and not len(change))])
    r=np.array(rows)
    print(r.sum(0),r[:,4].sum()/r[:,3].sum(),r[:,6].sum()/r[:,5].sum(),r[:,7].sum()/r[:,0].sum())
    (root/'b1/relation.json').write_text(json.dumps(rows))


if __name__=='__main__':run(Path(sys.argv[1]))
