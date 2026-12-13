"""Separate union restriction from the four-connectivity refinement."""
import sys,json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from regions015 import oracle


def run(p):
    with np.load(p) as d:
        row=[]
        for j in '01':
            m=d[j+'masks']
            u=np.unpackbits(m,axis=0,count=len(d[j+'xy']))[d[j+'used']].any(0)
            z=np.full(u.shape,-1,np.int32)
            if u.any():
                z[u]=np.unique(m[:,u].T.copy().view(f'V{len(m)}'),return_inverse=True)[1].ravel()
            row.append(oracle(z,d[j+'gt']))
        return row


if __name__=='__main__':
    root=Path(sys.argv[1])
    with Pool(6) as pool:
        result=pool.map(run,[root/'raw'/f'val-{i}.npz' for i in range(500)])
    (root/'coverage.json').write_text(json.dumps(result))
