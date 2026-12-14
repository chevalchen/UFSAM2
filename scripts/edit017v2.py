"""EXP-015 V2 control: use unchanged difference-region inference from a new V0 root."""
import sys
import json
import time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import torch
from eval015v2 import choose, models, Evidence, correspondence, hierarchy, iou
from train016 import load


def setup(root,cache):
    global nets, data, old
    torch.set_num_threads(1)
    nets=[models(root/'exp015_artifacts/v2a',i,['pair']) for i in range(3)]
    data=cache
    old=root/'exp016_artifacts/cache1'


def edit(job):
    split,i=job
    with np.load(data/f'{split}-{i}.npz') as d:
        if split=='val':
            x,s,_,_=load(old,split,i)
            x,s=x.numpy(),s[:2].numpy()
        else:
            x,s=d['x'],d['s']
        masks=np.unpackbits(d['masks'][:,:16],axis=-1,count=518).astype(bool)
        gt=np.unpackbits(d['gt'],axis=-1,count=518).astype(bool)
        best=d['score'][:,:16].argmax(-1)
    mapping=correspondence(x)
    rows=[]
    for m,support,target,k in zip(masks,s,gt,best):
        used=np.arange(16)==k
        e=Evidence(x,support.reshape(37,37),mapping)
        h3,_=choose(m,used,e,{},'H3r')
        edges=hierarchy(m,used)
        pred=[choose(m,used,e,net,'three',edges)[0] for net in nets]
        rows.append([iou(a,target) for a in (m[k],h3,*pred)])
    return split,i,rows


if __name__=='__main__':
    cache,out=map(Path,sys.argv[1:3])
    jobs=[(k,i) for k,n in [('val',500),('spin',639)] for i in range(n)]
    start=time.monotonic()
    with Pool(8,initializer=setup,initargs=(cache.parent.parent,cache)) as pool, out.open('x') as f:
        for i,r in enumerate(pool.imap(edit,jobs,chunksize=3)):
            print(json.dumps(r),file=f,flush=True)
            if i%50==0: print(i,time.monotonic()-start,flush=True)
