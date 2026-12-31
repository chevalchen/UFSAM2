"""Post-hoc audit. Run in full3, with EXP-019 v2r1 under the same project root."""
import json
from pathlib import Path
import numpy as np

summary = json.loads(Path('summary.json').read_text())
tags = ['G7', 'T1_Area', 'V2_Support', 'V2_Area']
assert len(list(Path('.').glob('*.jsonl'))) == 45
for ds, result in summary.items():
    rows, selections, controls = [], [], []
    folds = []
    for fold in range(len(result['folds']['G7'])):
        paths = sorted(Path('.').glob('pin*.jsonl')) if ds == 'partimagenet' else [Path(f'{ds}:{fold}.jsonl')]
        classes = {}
        n = 0
        for path in paths:
            old = Path('../../exp019_artifacts/v2r1') / path
            pairs = np.load(path.with_suffix('.npz'))['pairs']
            with path.open() as f, old.open() as ref:
                for line, prior, pair in zip(f, ref, pairs, strict=True):
                    i, c, d, picks = json.loads(line)
                    j, k, base, sel = json.loads(prior)
                    assert i == j == n and c == k and d['G7'] == base['F6_0-G7'] and picks[0] == sel[2]
                    assert all(h in opts for h, opts in zip(picks[1:], pair))
                    x = np.array([d[t] for t in tags]).reshape(4, 2, 2)
                    classes[c] = classes.get(c, 0) + x
                    rows.append(x)
                    selections.append(picks)
                    controls.append(pair)
                    n += 1
        a = np.stack(list(classes.values()))
        folds.append(100 * a[:, :, 0, 1] / a[:, :, 1, 1].clip(1))
    assert len(rows) == result['n']
    z = np.stack(rows)
    area = z[:, :, 0, 0] + z[:, :, 1, 1]
    assert (area == area[:, :1]).all()
    tp, union = z[:, :, 0, 1], z[:, :, 1, 1]
    ok = 2 * tp >= union.clip(1)
    pairs, picks = np.array(controls), np.array(selections)
    result['audit'] = dict(pair_changes=int((pairs[:, 1] != pairs[:, 2]).any(1).sum()),
                           pick_changes=int((picks[:, 2] != picks[:, 3]).sum()))
    for j, tag in enumerate(tags):
        np.testing.assert_allclose([f[:, j].mean() for f in folds], result['folds'][tag])
        # At fixed GT, union = GT + FP and FN = GT - TP.
        result['audit'][tag] = dict(
            gained=int((ok[:, j] & ~ok[:, 0]).sum()), lost=int((~ok[:, j] & ok[:, 0]).sum()),
            success=int(ok[:, j].sum()),
            fn_pp=float(100 * ((tp[:, 0] - tp[:, j]) / area[:, 0]).mean()),
            fp_pp=float(100 * ((union[:, j] - union[:, 0]) / area[:, 0]).mean()),
            classes_up=int(sum((f[:, j] > f[:, 0]).sum() for f in folds)),
            classes_down=int(sum((f[:, j] < f[:, 0]).sum() for f in folds)))
print(json.dumps(summary))
