"""Post-hoc diagnostic only. Separate branch selection from within-branch ranking."""
import json
import sys
from pathlib import Path
import numpy as np
from report017 import read, count


def diagnose(data, subset, last_only):
    x = {k:v[subset] for k,v in data.items()}
    n,l = x['hit'].shape
    r,j = np.arange(n)[:,None], np.arange(l)[None,:]
    y = x['iou'].transpose(0,1,3,2)[r,j,j].astype(float)
    scores = x['rank']
    def winner(ids):
        return np.asarray(ids)[scores[:,:,ids].argmax(-1)]
    mix = winner(range(16))
    actual = y[r,j,mix]
    eligible = y[:,:,:16].max(-1)>=.5
    # Recover intersection to the nearest pixel from IoU and the two areas.
    area = x['area'][r,j,mix]
    gt = x['gt']
    inter = np.rint(actual*(area+gt)/(1+actual))
    assert (inter<=np.minimum(area,gt)).all()
    precision = inter/np.maximum(1,area)
    recall = inter/np.maximum(1,gt)
    def errors(mask):
        key = (precision>=.5).astype(int)+2*(recall>=.5)
        return {k:count(mask & (key==i)) for i,k in enumerate(
            ['low_both','low_recall_only','low_precision_only','both_ge_half'])}
    valid = (gt>0) & ((j==l-1) if last_only else True)
    failed = valid & (actual<.5)
    out = dict(failed=errors(failed), hit_missing=errors(failed & x['hit'].astype(bool) & ~eligible),
               unselected=errors(failed & eligible))
    def success(z):
        return z[:,-1]>=.5 if last_only else (z>=.5).all(1)
    for k,b in [('Mix',8),('Threshold',16),('Query',20),('Support',24),('GT',28)]:
        branches = [list(range(i,i+4)) for i in (0,4,b,12)]
        pool = sum(branches,[])
        selected = y[r,j,winner(pool)]
        winners = np.stack([y[r,j,winner(ids)] for ids in branches],-1)
        routed = winners.max(-1)
        optimal = y[:,:,pool].max(-1)
        assert (routed>=selected).all() and (optimal>=routed).all()
        out[k] = dict(soft_dice=count(success(selected)),
                      best_of_four_winners=count(success(routed)), best_of_16=count(success(optimal)),
                      third_branch_lost=count(success(winners[:,:,2]) & ~success(selected)))
    return out


if __name__=='__main__':
    path = Path(sys.argv[1])
    a = read(path,'paco',500)
    b = read(path,'spin',639)
    print(json.dumps(dict(siblings=diagnose(a,a['parts'],False),parent=diagnose(a,~a['parts'],False),
                          subpart=diagnose(b,slice(None),True))))
