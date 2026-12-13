"""EXP-013 A: replay the ordinary adapter without changing SANSA or training."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def ratio(n, d):
    return float(n / d) if d else None


def audit(candidates, selected, targets, parent):
    """Arrays are boolean. Each prompt may choose only its own three masks."""
    rows = []
    for masks, idx, y in zip(candidates, selected, targets):
        pred = masks[idx]
        inter = (masks & y).sum(axis=(1, 2))
        union = (masks | y).sum(axis=(1, 2))
        fp = pred & ~y
        # Exact 10 or 01 recovery on internal horizontal/vertical boundaries.
        hits = total = merged = 0
        for axis in (0, 1):
            lo, hi = [slice(None)] * 2, [slice(None)] * 2
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            a, b = tuple(lo), tuple(hi)
            edge = parent[a] & parent[b] & (y[a] ^ y[b])
            total += edge.sum()
            hits += (edge & (pred[a] == y[a]) & (pred[b] == y[b])).sum()
            merged += (edge & pred[a] & pred[b]).sum()
        rows.append(dict(ious=(inter / union.clip(min=1)).tolist(), selected=int(idx),
                         fp_inside=int((fp & parent).sum()), fp_outside=int((fp & ~parent).sum()),
                         fn=int((y & ~pred).sum()), recall=ratio((pred & y).sum(), y.sum()),
                         edge_count=int(total), directed_recall=ratio(hits, total),
                         merged=ratio(merged, total)))
    native = [r['ious'][r['selected']] for r in rows]
    best = [max(r['ious']) for r in rows]
    return dict(prompts=rows, native=native, best=best, success=min(native) >= .5,
                attainable=min(best) >= .5, same_mask=bool(np.array_equal(
                    candidates[0][selected[0]], candidates[1][selected[1]])))


def summarize(rows):
    failed = [r for r in rows if not r['success']]
    parts = [p for r in failed for p in r['prompts'][(r['pair'][2] == -1):]
             if p['ious'][p['selected']] < .5]
    def mean(key):
        values = [p[key] for p in parts if p[key] is not None]
        return dict(n=len(values), mean=float(np.mean(values)) if values else None)
    inside, outside, missed = (sum(p[k] for p in parts) for k in ('fp_inside', 'fp_outside', 'fn'))
    return dict(n=len(rows), native=np.mean([r['native'] for r in rows], axis=0).tolist(),
                success=len(rows)-len(failed), attainable=sum(r['attainable'] for r in rows),
                recoverable=sum(r['attainable'] for r in failed),
                identical_failed=sum(r['same_mask'] for r in failed), failed_parts=len(parts),
                error_pixels=dict(in_parent=inside, outside=outside, missed=missed),
                recall=mean('recall'), directed_recall=mean('directed_recall'), merged=mean('merged'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--root', type=Path, default=Path('/data6/chensq/UFSAM2/exp012_artifacts'))
    p.add_argument('--sam', type=Path, default=Path('/data6/chensq/SANSA/pretrain/sam2_hiera_small.pt'))
    p.add_argument('--smoke', action='store_true', help='First two pairs per task only')
    args = p.parse_args()
    out, root, sam = args.out.resolve(), args.root.resolve(), args.sam.resolve()
    # run_exp010 (imported by run_exp012) changes the working directory.
    from run_exp012 import frame, F, torch, build_sansa, make_deterministic, build_prompt_dict
    base = root / 'ordinary_paired_v1'
    val, weights, ref = root / 'pilot_v1/val.json', base / 'ordinary.pth', base / 'ordinary.json'
    ds, reference = json.loads(val.read_text()), json.loads(ref.read_text())
    if len(ds['pairs']) != 500 or len(reference) != 500:
        raise ValueError('Expected the 500 EXP-012 validation pairs and their reference results')
    make_deterministic(0)
    torch.set_num_threads(3)
    model = build_sansa('small', [2, 3], .8, device='cuda', sam2_checkpoint=str(sam)).cuda().eval()
    state = torch.load(weights, map_location='cpu', weights_only=True)
    if set(state) != {n for n, _ in model.named_parameters() if 'adapter' in n}:
        raise ValueError('Expected ordinary adapter state only')
    model.load_state_dict(state, strict=False)
    model.audit_candidates = True
    out.mkdir(parents=True, exist_ok=False)
    def save(name, obj):
        (out / name).write_text(json.dumps(obj, indent=2, allow_nan=False))
    def digest(path):
        with path.open('rb') as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(2**20), b''):
                h.update(block)
            return h.hexdigest()
    save('inputs.json', dict(sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                             seed=0, smoke=args.smoke, torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(), hashes={str(x): digest(x) for x in (val, ref, sam, weights)}))
    groups = {'whole_part': [], 'part_part': []}
    with torch.no_grad():
        for pair, old in zip(ds['pairs'], reference):
            sid, qid, a, b = pair
            group = groups['whole_part' if a == -1 else 'part_part']
            if args.smoke and len(group) >= 2:
                continue
            if pair != [old[k] for k in ('s', 'q', 'a', 'b')]:
                raise ValueError(f'Pair order mismatch: {pair}')
            s, sm = frame(ds['parents'][str(sid)], (a, b))
            q, (ya, yb, parent) = frame(ds['parents'][str(qid)], (a, b, -1))
            imgs = torch.stack([s, q])[None].cuda()
            choices, indices = [], []
            for source in sm:
                result = model(imgs, build_prompt_dict(source[None, None], 'mask', 1, False, 'cuda'))
                masks = F.interpolate(result['candidate_logits'].float(), size=ya.shape,
                                      mode='bilinear', align_corners=False)[0] > 0
                idx = result['selected_candidate_index'].item()
                if len(masks) != 3 or not torch.equal(masks[idx], result['pred_masks'][-1] > 0):
                    raise ValueError(f'Candidate reconstruction mismatch: {pair}')
                choices.append(masks.cpu().numpy())
                indices.append(idx)
            row = audit(choices, indices, [y.bool().cpu().numpy() for y in (ya, yb)], parent.bool().cpu().numpy())
            if not np.allclose(row['native'], old['ious'], atol=1e-6, rtol=0):
                raise ValueError(f'Ordinary replay mismatch: {pair} {row["native"]} vs {old["ious"]}')
            group.append(dict(pair=pair, **row))
    summary = {}
    for name, rows in groups.items():
        if len(rows) != (2 if args.smoke else 250):
            raise ValueError(name)
        summary[name] = summarize(rows)
    save('pairs.json', groups)
    save('summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
