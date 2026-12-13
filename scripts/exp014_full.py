"""Replay EXP-008 loaders and evaluator with GF-SAM-S2S."""
import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import run_exp014 as base
from run_exp014 import torch, np, F

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT/'exp008_artifacts'
SRC = ROOT/'experiment_worktrees/exp008-run-v1/UFSAM2'
os.chdir(SRC)
sys.path.insert(0, str(SRC))
from datasets import build_dataset
from util.metrics import Evaluator, AverageMeter
from util.commons import make_deterministic


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dataset(name, fold):
    make_deterministic(0)
    ds = build_dataset(name,'val',SimpleNamespace(data_root='/data6/chensq/datasets',fold=fold,shots=1))
    if name == 'paco_part':
        load = ds.load_frame
        def capture():
            out = load()
            ds.names = out[4:6]
            return out
        ds.load_frame = capture
    if name != 'fss':
        ref = next(x for x in json.loads((OLD/'eval_parts_v1/fold-results.json').read_text())
                   if (x['dataset'],x['shots'],x['fold']) == (name,1,fold))
        assert len(ds)==ref['episodes'] and list(getattr(ds,'class_ids_ori',ds.class_ids))==ref['class_ids']
    else:
        assert len(ds)==2400
    return ds


def episodes(ds, name, replay=True):
    recorded = []
    if name == 'fss':
        lines = (OLD/'eval_fss1000_v1/1shot-episodes.jsonl').read_text().splitlines()
        ref = list(map(json.loads,lines))
    if replay:
        transform = ds.transform
        def tap(img):
            recorded.append(img)
            return transform(img)
        ds.transform = tap
    for i,b in enumerate(torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False,num_workers=0)):
        if name=='paco_part':
            q,s = ds.names
        else:
            q,s = b['query_name'][0], [k[0] for k in b['support_names']]
        def path(p):
            return str(p).removeprefix('/data6/chensq/datasets/')
        ids = dict(query=path(q),supports=list(map(path,s)),class_id=int(b['class_id']))
        if name=='fss':
            assert ids==ref[i], (i,ids,ref[i])
        assert len(s)==1 and 'query_ignore_idx' not in b
        ids['ignore']=None
        ids['digest']=hashlib.sha256(b''.join(b[k].numpy().tobytes() for k in
            ['query_img','support_imgs','query_mask','support_masks'])).hexdigest()
        if replay:
            assert len(recorded)==2
        yield i,ids,b,recorded
        recorded.clear()


def check(out):
    manifest=json.loads((OLD/'eval_parts_v1/manifest.json').read_text())
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==manifest['git_sha']
    for p,h in manifest['sha256'].items():
        if '/datasets/' in p:
            assert sha(p)==h
    assert sha(OLD/'eval_fss1000_v1/1shot-episodes.jsonl')=='6fc29f27a04b062a5ec15fdbe2a637c9a84bba2ebc6d5c2e5886e7a9fa664a23'
    audit=[json.loads(l.split('candidate_audit ')[1]) for l in
           (ROOT/'exp009_artifacts/paco_f0_s1_audit_v2/off.log').read_text().splitlines() if 'candidate_audit ' in l]
    result={}
    for name in ('pascal_part','paco_part','fss'):
        for replay in (False,True):
            rows=[]
            for i,ids,b,_ in episodes(dataset(name,0),name,replay):
                assert ((b['query_mask']==0)|(b['query_mask']==1)).all()
                if name=='paco_part':
                    a=audit[i]
                    assert (ids['query'],ids['supports'],ids['class_id']) == (
                        ast.literal_eval(a['query'])[0],[x[0] for x in ast.literal_eval(a['supports'])],a['class'])
                rows.append(ids)
                if i==99:
                    break
            if replay:
                assert rows==result[name] and len(rows)==100
                print('verified',name,len(rows))
            result[name]=rows
    (out/'protocol.json').write_text(json.dumps(result))


@torch.inference_mode()
def run(out, jobs, smoke):
    make_deterministic(0)
    model=base.build()
    prefix=json.loads((out/'protocol.json').read_text())
    for job in jobs:
        name,fold=job.split(':')
        ds=dataset(name,int(fold))
        meter=AverageMeter(name,ds.class_ids,ds.nclass)
        dest=out/(('smoke-' if smoke else '')+job)
        path=dest.with_suffix('.jsonl')
        saved=list(map(json.loads,path.read_text().splitlines())) if path.exists() else []
        start=time.monotonic()
        times=[]
        with path.open('a') as f:
            for i,ids,b,images in episodes(ds,name):
                if i<100 and fold=='0':
                    assert prefix[name][i]==ids
                if i<len(saved):
                    r=saved[i]
                    assert (r['i'],r['ids'])==(i,ids)
                    inter,union=[torch.tensor(r[k],device='cuda') for k in ('inter','union')]
                else:
                    q,s=[base.transform(img)[None].cuda() for img in images]
                    mask=F.interpolate(b['support_masks'].cuda(),(1024,1024),mode='nearest')
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t=time.monotonic()
                    model.set_reference(s[None],mask)
                    model.set_target(q)
                    pred,_=model.predict()
                    torch.cuda.synchronize()
                    elapsed=time.monotonic()-t
                    peak=torch.cuda.max_memory_allocated()
                    model.clear()
                    model.parts=[]
                    hard=F.interpolate(pred[None],b['query_mask'].shape[-2:],mode='nearest')[0]
                    inter,union=Evaluator.classify_prediction(hard,b,device=hard.device)
                    r=dict(i=i,ids=ids,inter=inter.tolist(),union=union.tolist(),seconds=elapsed,peak=peak)
                    print(json.dumps(r),file=f,flush=True)
                times.append(r['seconds'])
                meter.update(inter,union,b['class_id'].cuda())
                if i%100==0:
                    print(job,i,len(ds),np.mean(times))
                if smoke and i==1:
                    break
        assert len(times)==(2 if smoke else len(ds)) and len(saved)<=len(times)
        miou,fb,_=meter.compute_iou()
        rows=list(map(json.loads,path.read_text().splitlines()))
        summary=dict(miou=miou,fb=float(fb),n=len(times),seconds=sum(times),wall=time.monotonic()-start,
                     peak=max(x['peak'] for x in rows),p95=np.percentile(times,95),
                     digest=hashlib.sha256(json.dumps([x['ids'] for x in rows]).encode()).hexdigest(),
                     output_sha=sha(path),classes=list(map(int,getattr(ds,'class_ids_ori',ds.class_ids))),
                     inter=meter.intersection_buf[:,list(ds.class_ids)].tolist(),
                     union=meter.union_buf[:,list(ds.class_ids)].tolist())
        dest.with_suffix('.json').write_text(json.dumps(summary))
        print(job,miou,float(fb))


if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    if sys.argv[2]=='check':
        check(out)
    else:
        run(out,sys.argv[3:],sys.argv[2]=='smoke')
