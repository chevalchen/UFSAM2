"""Frozen EXP-015 V2 pilot on raw/{val,train}-i.npz. NumPy only."""
import argparse
import json
from pathlib import Path

import numpy as np


def hierarchy(masks, used, limit=16):
    """Keep actual union, then identify the nearest larger enclosing mask."""
    u = masks[used].any(0)
    if not u.any():
        return u, []
    # Include U as a virtual root. Keep small proposals before their ancestors.
    pool = [(int(i), masks[i] & u) for i in range(len(masks))]
    pool.sort(key=lambda x: (int(x[1].sum()), x[0]))
    keep = []
    for idx, m in pool:
        n = int(m.sum())
        if n < 16 or n >= .95 * u.sum():
            continue
        if any((m & a).sum() >= .95 * (m | a).sum() for _, a in keep):
            continue
        keep.append((idx, m))
    nodes = keep + [(-1, u)]
    edges = []
    for j, (idx, child) in enumerate(keep):
        n = int(child.sum())
        for pid, parent in nodes[j+1:]:
            if parent.sum() < 1.10*n or (parent & child).sum() < .95*n:
                continue
            extra = parent & ~child
            edges.append((idx, pid, extra))
            break
    # Cap by area to keep diagnostic costs bounded; preserve candidate IDs.
    edges.sort(key=lambda e: (-int(e[2].sum()), e[0]))
    return u, edges[:limit]


def correspondence(features, k=16, tau=.07):
    # Each support location reads query occupancy. No query labels here.
    s, q = np.asarray(features, dtype=np.float32)
    s = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-8)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    a = s @ q.T
    idx = np.argsort(-a, axis=1, kind="stable")[:, :k]
    score = np.take_along_axis(a, idx, axis=1)
    w = np.exp((score-score.max(1, keepdims=True))/tau)
    return idx, w/w.sum(1, keepdims=True)


def project(mask, mapping):
    idx, weights = mapping
    g = int(np.sqrt(len(idx)))
    if mask.shape[0] != mask.shape[1] or mask.shape[0] % g or g*g != len(idx):
        raise ValueError("Expected a square mask aligned with a square patch grid")
    p = mask.shape[0]//g
    occupancy = mask.reshape(g,p,g,p).mean((1,3)).ravel()
    return (occupancy[idx]*weights).sum(1)


def soft_iou(p, y):
    inter = np.dot(p, y)
    return float(inter/max(1e-12, p.sum()+y.sum()-inter))


def predict(masks, used, support, mapping):
    u, edges = hierarchy(masks, used)
    y = support.ravel().astype(float)
    base = project(u, mapping)
    score = soft_iou(base, y)
    gains = [soft_iou(np.clip(base-project(d, mapping), 0, 1), y)-score
             for _, _, d in edges]
    action = int(np.argmax([0.] + gains))-1 if y.sum() else -1
    pred = u if action < 0 else u & ~edges[action][2]
    return pred, u, edges, gains, action


def evaluate(data):
    mapping = correspondence(data["features"])
    for j in "01":
        masks = np.unpackbits(data[j+"masks"], axis=0, count=len(data[j+"xy"])).astype(bool)
        pred, u, edges, gains, action = predict(masks, data[j+"used"], data[j+"support"], mapping)
        gt = data[j+"gt"].astype(bool)
        def iou(m):
            return float((m & gt).sum()/max(1,(m | gt).sum()))
        old = iou(u)
        if abs(old-float(data[j+"iou"])) > 1e-6:
            raise ValueError("B0 replay mismatch")
        edits = [dict(child=c, parent=p, area=int(d.sum()), support_gain=g,
                      true_gain=iou(u & ~d)-old) for (c,p,d),g in zip(edges,gains)]
        yield dict(slot=int(j), base=old, final=iou(pred), action=action, edits=edits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", choices=["val","train"], default="val")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    count = 500 if args.split=="val" else 600
    if args.limit is not None:
        if not 1 <= args.limit <= count:
            p.error("limit outside split")
        count = args.limit
    with args.output.open("x", encoding="utf8") as f:
        for i in range(count):
            with np.load(args.raw/f"{args.split}-{i}.npz") as data:
                for row in evaluate(data):
                    print(json.dumps(dict(i=i, **row), allow_nan=False),file=f,flush=True)
