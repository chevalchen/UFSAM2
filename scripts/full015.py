"""Paired full C2 replay. Each job resumes only its own verified prefix."""
import json,sys,time,multiprocessing
from collections import deque
from pathlib import Path
import regions015 as reg
from sgra015 import *
from cache015 import ART,build,predict as frozen
import exp014_full as ref


def process(item,features):
    t=time.monotonic()
    z,m=reg.initial(item)
    for lim,y in reg.compress(z,features[1],m,128):
        if lim==128:break
    r=reg.describe(y,features,item,m)
    return {k:r[k] for k in FIELDS},time.monotonic()-t


def load(out):
    dev=out.parent/'b1'
    selected=json.loads((dev/'results.json').read_text())['selected']
    heads={}
    for name in ('M1','M2','M3'):
        net=Head(name)
        path=dev/(name+'.pt')
        assert ref.sha(path)==json.loads((dev/'training.json').read_text())[name]['sha']
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        heads[name]=net.eval()
    return heads,[x[0] for x in selected]


def classify(p,b):
    i,u=ref.Evaluator.classify_prediction(p[None].float(),b,device=torch.device('cuda'))
    return [i.tolist(),u.tolist()]


@torch.inference_mode()
def run(out,job,smoke,model,pool):
    start=time.time()
    heads,selected=load(out)
    modes=MODES if smoke else selected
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
        task,i,ids,b,orig,seconds,peak=queue.popleft()
        cpu,rtime=task.get()
        d=tensors(cpu)
        scores={}
        times={}
        for k in modes:
            t=time.perf_counter()
            p=predict(d,k,heads)
            assert not (p&(d['z']<0)).any()
            if k=='B0' or not d['ok'] or not len(d['x']):
                p=orig
            elif orig.shape!=p.shape:
                p=F.interpolate(p[None,None].float(),orig.shape,mode='nearest')[0,0].bool()&orig
            assert not (p&~orig).any()
            times[k]=time.perf_counter()-t
            scores[k]=classify(p,b)
        row=dict(i=i,ids=ids,scores=scores,times=times,region=rtime,base=seconds,peak=peak,
                 n=len(d['x']),invalid=not bool(d['ok']))
        add(row)
        print(json.dumps(row),file=stream,flush=True)
        if i%100==0:print(job,i,time.time()-start)
    with log.open('a') as stream:
        for i,ids,b,images in ref.episodes(ds,name):
            if smoke and i>=100:break
            assert ids==old[i]['ids']
            if i<len(saved):
                assert saved[i]['ids']==ids and saved[i]['i']==i
                if smoke:assert set(saved[i]['scores'])==set(MODES)
                add(saved[i])
                continue
            q,s=[ref.base.transform(x).cuda() for x in images]
            mask=F.interpolate(b['support_masks'].cuda(),(1024,1024),mode='nearest')[0,0]
            item,features,pred=frozen(model,s,q,mask)
            orig=F.interpolate(pred[None],b['query_mask'].shape[-2:],mode='nearest')[0,0].bool().cpu()
            assert classify(orig,b)==[old[i]['inter'],old[i]['union']],(job,i)
            task=pool.apply_async(process,(item,torch.cat(features).cpu().numpy()))
            queue.append((task,i,ids,{'query_mask':b['query_mask']},orig,item['seconds'],item['peak']))
            if len(queue)>=6:finish()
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
    with multiprocessing.get_context('fork').Pool(3) as pool:
        model=build()
        for job in sys.argv[3:]:
            run(Path(sys.argv[1]),job,sys.argv[2]=='smoke',model,pool)
