"""Post-hoc accounting of changes from B4. Never used for selection."""
import json
import sys
from pathlib import Path
import numpy as np


def breakdown(root):
    results = {}
    for ds in ("pascal_part","paco_part","pin","fss"):
        folds = []
        for path in sorted(root.glob(ds+"*.jsonl")):
            rows = []
            for line in path.open():
                i,c,d,z = json.loads(line)
                g5 = z[3]
                j = int(g5[0])//4
                u = np.array([d["D0-F6_0-G1"],d["D0-F6_0-G5"]])[:,:,1,0]
                if j==3:
                    assert (u[0]==u[1]).all()
                rows.append([j,*list(u[:,0]/np.maximum(1,u[:,1]))])
            folds.extend(rows)
        a = np.array(folds)
        j,b,m = a.T
        parts = []
        for k in range(4):
            take = j==k
            parts.append(dict(count=int(take.sum()),wins=int(((m>b)&take).sum()),
                         losses=int(((m<b)&take).sum()),points=float(((m-b)*take).mean()*100)))
        results[ds] = dict(n=len(a),parts=parts,delta=float((m-b).mean()*100))
    return results


if __name__=="__main__":
    print(json.dumps(breakdown(Path(sys.argv[1]))))
