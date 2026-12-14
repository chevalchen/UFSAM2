"""Paired diagnostics for EXP-017. Inputs are directories of completed runs."""
import json
import sys
from pathlib import Path
import numpy as np


def read(path, name, n):
    rows = []
    for i in range(n):
        with np.load(path/f'{name}-{i}.npz') as a:
            rows.append({k:a[k] for k in ('iou','other','rank','hit','gt','parts','area') if k in a})
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def count(a):
    return int(a.sum())


def percent(a):
    return (100*a.astype(float).mean(0)).round(3).tolist()


def report(data, subset, levels):
    x = {k:v[subset] for k,v in data.items()}
    iou, rank = x['iou'], x['rank']
    n, l, m, _ = iou.shape
    assert (l,m) == (len(levels),40) and np.isfinite(rank).all() and np.isfinite(iou).all()
    row, col = np.arange(n)[:,None], np.arange(l)[None,:]
    hit = x['hit'].astype(bool)
    both = hit.all(1)
    target = iou.transpose(0,1,3,2)[row,col,col]
    results = dict(n=n, levels=levels, empty=(x['gt']==0).sum(0).tolist(),
                   hits=hit.sum(0).tolist(), all_hit=count(both))
    pools = {'Mix':list(range(16)), 'Peak':list(range(4))}
    for i,k in enumerate(('Threshold','Query','Support','GT')):
        ids = list(range(16+i*4,20+i*4))
        pools[k] = ids
        pools['Raw'+k] = [36+i]
        pools['Mix'+k] = list(range(8))+ids+list(range(12,16))
    pools['GTPoint'] = list(range(32,36))
    methods = {}
    for name,ids in pools.items():
        idx = np.full((n,l),ids[0]) if len(ids)==1 else np.array(ids)[rank[:,:,ids].argmax(-1)]
        matrix = iou[row,col,idx]
        actual = matrix[row,col,col]
        oracle = target[:,:,ids].max(-1)
        assert (actual<=oracle).all()
        good, possible = actual>=.5, oracle>=.5
        success, reachable = good.all(1), possible.all(1)
        if name=='Mix':
            baseline, eligible = success, reachable
            gap = both & ~eligible
            misses = hit & ~possible
            results.update(matrix=percent(matrix), hit_no_candidate=count(gap),
                           hit_not_selected=count(both & eligible & ~success),
                           hit_success=count(both & success), success_without_all_hits=count(~both & success),
                           hit_missing_per_level=misses.sum(0).tolist())
            if levels[0]=='a' or l==3:
                cut = slice(None) if l==2 else slice(2,3)
                other = x['other'][row,col,idx]
                alts = ([other, matrix[row,col,1-col]] if l==2 else
                        [matrix[:,:,0],matrix[:,:,1],other])
                alt = np.stack(alts,axis=-1)[:,cut]
                best = np.where(alt.max(-1)>=.5,alt.argmax(-1),len(alts))
                names = ['whole','paired','unmatched'] if l==2 else ['whole','part','sibling','unmatched']
                for key, mask in [('failed',~good), ('hit_no_candidate_prompt',misses),
                                  ('unselected_prompt',possible & ~good)]:
                    results[key] = {k:count((best==j)&mask[:,cut]) for j,k in enumerate(names)}
        methods[name] = dict(iou=percent(actual), best_iou=percent(oracle), success=count(success),
            reachable=count(reachable), good=good.sum(0).tolist(), possible=possible.sum(0).tolist(),
            gain=count(success & ~baseline), loss=count(~success & baseline),
            add_possible=count(reachable & ~eligible), lose_possible=count(~reachable & eligible),
            repair_gap=[count(gap & reachable),count(gap & success)],
            repair_prompt=(misses & possible).sum(0).tolist())
    results['methods'] = methods
    return results


if __name__=='__main__':
    pa,sp = map(Path,sys.argv[1:])
    audit = json.loads((sp/'spin.json').read_text())
    overlap = np.array([any(f.startswith('test/') for f in r['files']) for r in audit['rows']])
    assert len(overlap)==639 and count(overlap)==238
    paco,spin = read(pa,'paco',500),read(sp,'spin',len(overlap))
    parts = paco['parts']
    assert parts.dtype==bool and count(parts)==250
    levels = ['whole','part','subpart']
    out = dict(audit=audit['audit'], siblings=report(paco,parts,['a','b']),
        parent=report(paco,~parts,['whole','part']), spin=report(spin,slice(None),levels),
        disjoint=report(spin,~overlap,levels), overlap=report(spin,overlap,levels))
    print(json.dumps(out,ensure_ascii=False,allow_nan=False))
