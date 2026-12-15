"""Read EXP-018 full1 with Python 3 and NumPy from the output directory."""
import json
from pathlib import Path

import numpy as np


def analyze():
    report = json.loads(Path("summary.json").read_text())
    arms = report["arms"]
    keys = [f"{a}-{i}" for a in arms for i in range(3)]
    pairs = ["D1-D0", "D2-D0", "D2-D1", "D3-D2", "D4b-D2", "D6i-D2", "D3-D0", "D3-D1"]
    rng = np.random.default_rng(1802)
    out = {}
    for ds in ("pascal_part", "paco_part"):
        folds, draws = [], []
        for f in range(4):
            job = f"{ds}:{f}"
            ref = report["folds"][job]
            totals = {}
            with open(job + ".jsonl") as src:
                for i, line in enumerate(src):
                    row = json.loads(line)
                    assert i == row["i"]
                    c = row["ids"]["class_id"]
                    z = np.array([row["scores"][k] for k in keys], dtype=np.int64)
                    totals[c] = totals.get(c, 0) + z.reshape(len(keys), 2, 2)[:, :, 1]
            assert i + 1 == ref["n"]
            x = np.stack([totals[k] for k in sorted(totals)])
            v = 100 * x[:, :, 0] / np.maximum(x[:, :, 1], 1)
            np.testing.assert_allclose(v.mean(0), [ref["miou"][k] for k in keys], atol=1e-9, rtol=0)
            m = v.reshape(len(x), len(arms), 3).mean(2)
            folds.append(m)
            draws.append(m[rng.integers(len(m), size=(10000, len(m)))].mean(1))
        boot = np.mean(draws, axis=0)
        out[ds] = {"class_counts": list(map(len, folds))}
        for pair in pairs:
            a, b = map(arms.index, pair.split("-"))
            d = [v[:, a] - v[:, b] for v in folds]
            out[ds][pair] = dict(
                folds=[float(v.mean()) for v in d],
                wins=int((np.concatenate(d) > 0).sum()),
                ties=int((np.concatenate(d) == 0).sum()),
                interval=np.percentile(boot[:, a] - boot[:, b], [2.5, 97.5]).tolist(),
            )
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
