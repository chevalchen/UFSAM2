"""Post-hoc Dev-A single-click pilot. Preserve G7 unless extra evidence improves Dice."""
from pathlib import Path
import numpy as np
import json,sys
E=Path('/data6/chensq/UFSAM2/exp020_artifacts')
def run():
    scores=[]
    for i in range(500):
        with np.load(E/f'n2/data/A{i}.npz') as d,np.load(E/f'u1/A{i}.npz') as u:
            assert np.array_equal(d['row'],u['row'])
            for j,c in enumerate(d['row'][2:]):
                scores.append((c,d['hit'][j],d['score'][j],d['native'][j],u['v'][j],d['truth'][j]))
    c,hit,s,y,v,truth=map(np.array,zip(*scores))
    j=np.arange(len(c))
    dice,sem,area,iou=v.transpose(2,0,1)
    g7=y[j,s.argmax(1)]
    best=y.max(1)
    methods={'G7':g7,'native_upper':best,'single_upper':iou.max(1),
             'joint_upper':np.maximum(best,iou.max(1))}
    for k in range(10):methods[f'level{k+1}']=iou[:,k]
    methods['single_dice']=iou[j,dice.argmax(1)]
    methods['single_sem']=iou[j,sem.argmax(1)]
    for margin in (0,.025,.05,.1):
        methods[f'union_{margin}']=np.where(dice.max(1)>s.max(1)+margin,methods['single_dice'],g7)
    methods['consensus']=np.where((sem.argmax(1)==dice.argmax(1))&(dice.max(1)>s.max(1)),methods['single_dice'],g7)
    result={}
    for name,keep in [('part',c>=0),('part_valid',(c>=0)&(truth>0)),('whole',c==-1)]:
        miss=keep&hit&(best<.5)
        r=dict(n=int(keep.sum()),missing=int(miss.sum()),methods={})
        for tag,z in methods.items():
            good=z>=.5
            r['methods'][tag]=dict(iou=float(100*z[keep].mean()),rescue=int((miss&good).sum()),
                 lost=int((keep&(g7>=.5)&~good).sum()),added=int((keep&(g7<.5)&good).sum()))
        result[name]=r
    for name,keep in [('swap',c[::2]>=0),('whole_part',c[::2]<0)]:
        result[name]={k:int((z.reshape(-1,2)[keep]>=.5).all(1).sum()) for k,z in methods.items()}
    return result
if __name__=='__main__':
    print(json.dumps(run(),allow_nan=False))
