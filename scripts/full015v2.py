"""Paired full C2 replay. Each job resumes only its own verified prefix."""
import json,sys,time,multiprocessing
from collections import deque
from pathlib import Path
import regions015 as reg
from sgra015 import *
from cache015 import ART,build,predict as frozen
import exp014_full as ref


from eval015v2 import Evidence,correspondence,choose,apply,models
from unittest.mock import patch

NET=None
def process(item,features,v):
    global NET
    if NET is None:NET=models(v,0,['pair'])
    t=time.monotonic()
    m=np.unpackbits(item['masks'],axis=0,count=len(item['xy'])).astype(bool)
    e=Evidence(features,item['support'],correspondence(features))
    shared=time.monotonic()-t
    result={}
    for k in ['H3r','three']:
        t=time.monotonic()
        p,tr=choose(m,item['used'],e,NET,k)
        result[k]=(p,tr,time.monotonic()-t)
    return result,shared


def classify(p,b):
    i,u=ref.Evaluator.classify_prediction(p[None].float(),b,device=torch.device('cuda'))
    return [i.tolist(),u.tolist()]


@torch.inference_mode()
def run(out,job,smoke,model,pool):
    start=time.time()
    selected=['R0','H3r','three']
    modes=selected
    print(job,modes)
    name,fold=job.split(':')
    ds=ref.dataset(name,int(fold))
    history=ART/'c2'/(job+'.jsonl')
    summary=json.loads(history.with_suffix('.json').read_text())
    assert ref.sha(history)==summary['output_sha']
    old=list(map(json.loads,history.read_text().splitlines()))
    assert len(old)==len(ds)
    log=out/(job+'.jsonl')
    saved=list(map(json.loads,log.read_text().splitlines())) if log.exists() else []
    meters={k:ref.AverageMeter(name,ds.class_ids,ds.nclass) for k in selected}
    queue=deque()
    def add(row):
        for k in selected:
            meters[k].update(*(torch.tensor(x,device='cuda') for x in row['scores'][k]),
                             torch.tensor([row['ids']['class_id']],device='cuda'))
    def finish():
        task,i,ids,b,orig,seconds,peak,native,u=queue.popleft()
        cpu,rtime=task.get()
        scores={}
        times={}
        traces={}
        for k in modes:
            t=time.perf_counter()
            if k=='R0':
                p=F.interpolate(u[None,None].float(),orig.shape,mode='nearest')[0,0].bool()&orig
                dt=0.
            else:
                mask,tr,dt=cpu[k]
                traces[k]=tr
                if native is None:
                    p=torch.from_numpy(mask)
                else:
                    state=orig.numpy()
                    for op in tr:
                        state=apply(native,orig.numpy(),state,op)
                    p=torch.from_numpy(state)
                if not tr:assert torch.equal(p,orig)
            assert not (p&~orig).any()
            times[k]=time.perf_counter()-t+dt
            scores[k]=classify(p,b)
        row=dict(i=i,ids=ids,scores=scores,times=times,region=rtime,base=seconds,peak=peak,
                 traces=traces,invalid=False)
        add(row)
        print(json.dumps(row),file=stream,flush=True)
        if i%100==0:print(job,i,time.time()-start)
    with log.open('a') as stream:
        for i,ids,b,images in ref.episodes(ds,name):
            if smoke and i>=100:break
            assert ids==old[i]['ids']
            if i<len(saved):
                assert saved[i]['ids']==ids and saved[i]['i']==i
                if smoke:assert set(saved[i]['scores'])==set(selected)
                add(saved[i])
                continue
            q,s=[ref.base.transform(x).cuda() for x in images]
            mask=F.interpolate(b['support_masks'].cuda(),(1024,1024),mode='nearest')[0,0]
            native=[]
            size=b['query_mask'].shape[-2:]
            generate=model.generate_sam_masks
            def capture(*args):
                parts=generate(*args)
                if size[0]!=518:
                    native.extend(F.interpolate(x.float(),size,mode='nearest')[:,0].bool().cpu().numpy() for x in parts)
                return parts
            with patch.object(model,'generate_sam_masks',capture):
                item,features,pred=frozen(model,s,q,mask)
            native=np.concatenate(native) if native else None
            u=F.interpolate(pred[None],(518,518),mode='nearest')[0,0].bool().cpu()
            orig=F.interpolate(pred[None],b['query_mask'].shape[-2:],mode='nearest')[0,0].bool().cpu()
            assert classify(orig,b)==[old[i]['inter'],old[i]['union']],(job,i)
            task=pool.apply_async(process,(item,torch.cat(features).cpu().numpy(),out.parent))
            queue.append((task,i,ids,{'query_mask':b['query_mask']},orig,item['seconds'],item['peak'],native,u))
            if len(queue)>=8:finish()
        while queue:finish()
    records=list(map(json.loads,log.read_text().splitlines()))
    assert len(records)==(100 if smoke else len(ds))
    if smoke:return
    result={}
    for k,meter in meters.items():
        miou,fb,_=meter.compute_iou()
        result[k]=dict(miou=miou,fb=float(fb),inter=meter.intersection_buf[:,list(ds.class_ids)].tolist(),
                       union=meter.union_buf[:,list(ds.class_ids)].tolist(),ms=1000*np.mean([r['times'][k] for r in records]))
    info=dict(results=result,n=len(ds),wall=time.time()-start,classes=summary['classes'],digest=summary['digest'],
              peak=max(r['peak'] for r in records),invalid=sum(r['invalid'] for r in records),
              region=sum(r['region'] for r in records),base=sum(r['base'] for r in records),sha=ref.sha(log))
    log.with_suffix('.json').write_text(json.dumps(info))


if __name__=='__main__':
    torch.set_num_threads(1)
    with multiprocessing.get_context('fork').Pool(4) as pool:
        model=build()
        for job in sys.argv[3:]:
            run(Path(sys.argv[1]),job,sys.argv[2]=='smoke',model,pool)
