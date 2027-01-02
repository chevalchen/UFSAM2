"""Read-only post hoc audit. Run from exp020_artifacts/full4b under sam2coco."""
from pathlib import Path
import json
import numpy as np

summary = json.loads(Path('summary.json').read_text())
tags = list(summary['fss']['miou'])
assert tags == 'G7 Fixed Response Support Area SwapArea SwapSupport Wider Fallback'.split()
assert len(list(Path('.').glob('*.jsonl'))) == 45
for ds, result in summary.items():
    audit = dict(gated=0, changed_pair=0, changed_pick=0, saturated=0,
                 gated_effect=0., ungated_effect=0., classes_up=0, classes_down=0)
    nf = len(result['folds']['Support'])
    count = 0
    for fold in range(nf):
        paths = sorted(Path('.').glob('pin*.jsonl')) if ds == 'partimagenet' else [Path(f'{ds}:{fold}.jsonl')]
        rows, gates, labels = [], [], []
        for path in paths:
            diag = np.load(path.with_suffix('.npy'))
            assert sorted(diag[:, 0]) == list(range(len(diag)))
            with path.open() as f, (Path('../full3') / path).open() as ref:
                for n, (line, prior, rec) in enumerate(zip(f, ref, diag, strict=True)):
                    i,c,d,p = json.loads(line)
                    j,k,base,sel = json.loads(prior)
                    assert i == j == len(rows) and c == k and n != rec[0]
                    assert d['G7'] == base['G7'] and d['Area'] == base['T1_Area']
                    assert p[0] == sel[0] and p[4] == sel[1]
                    gate = bool(rec[1])
                    pairs = rec[2:].reshape(7,2)
                    assert all(h in pair for h,pair in zip(p[1:-1],pairs,strict=True))
                    assert pairs[0].tolist() == [7,15]
                    assert np.array_equal(pairs[6],np.minimum(pairs[2]+int(gate),[9,19]))
                    assert d['Fallback'] == d['G7' if gate else 'Support']
                    if not gate: assert d['Support'] == d['Wider']
                    audit['gated'] += int(gate)
                    audit['changed_pair'] += int(any(pairs[6]!=pairs[2]))
                    audit['saturated'] += int(gate and all(pairs[2]==[9,19]))
                    audit['changed_pick'] += int(p[7]!=p[3])
                    rows.append(np.array([d[t] for t in tags]).reshape(len(tags),2,2))
                    gates.append(gate)
                    labels.append(c)
        count += len(rows)
        lab, g, z = np.array(labels),np.array(gates),np.stack(rows)
        idx = np.unique(lab,return_inverse=True)[1]
        totals = np.zeros((idx.max()+1,len(tags),2,2))
        np.add.at(totals,idx,z)
        u = totals[:,:,1,1].clip(1)
        iou = totals[:,:,0,1]/u
        np.testing.assert_allclose(100*iou.mean(0),[result['folds'][t][fold] for t in tags])
        audit['classes_up'] += int((iou[:,3]>iou[:,1]).sum())
        audit['classes_down'] += int((iou[:,3]<iou[:,1]).sum())
        if ds == 'fss':
            area = z[:,0,0,0]+z[:,0,1,1]
            for name,mask in [('triggered',g),('other',~g)]:
                stats = {}
                for j in [1,3,7]:
                    delta = (z[mask,j,:,1]-z[mask,0,:,1])/area[mask,None]*100
                    stats[tags[j]] = dict(fn_pp=float(-delta[:,0].mean()),fp_pp=float(delta[:,1].mean()))
                audit[name] = stats
        # Exact per-class G7 minus Support = (delta TP - IoU_support * delta union) / union_G7.
        diff = z[:,0,:,1]-z[:,3,:,1]
        term = (diff[:,0]-iou[idx,3]*diff[:,1])/u[idx,0]*100/len(u)/nf
        audit['gated_effect'] += float(term[g].sum())
        audit['ungated_effect'] += float(term[~g].sum())
    assert count==result['n'] and audit['gated']==result['gated']
    np.testing.assert_allclose(audit['gated_effect']+audit['ungated_effect'],
                               result['miou']['G7']-result['miou']['Support'])
    print(ds,json.dumps(audit))
