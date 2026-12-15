"""Replay the full two-benchmark protocol on frozen Stage 1 weights."""
from full016 import ahead,batches,counts,episodes,build,ref,torch,F,base,Head,json,time,Path,sys,os
from exp016v2 import decode,rank,plan

ARMS="D0 D1 D2 D3 D4b D6i".split()
KEYS=[f"{a}-{s}" for a in ARMS for s in range(3)]
JOBS=[f"{name}:{fold}" for name in ("pascal_part","paco_part") for fold in range(4)]
SIZE={k:959 if k=="pascal_part:1" else 2500 for k in JOBS}


def predict(model,p,size):
    pos,neg,dense,_,_=plan(p,torch.ones_like(p))
    native=[]
    scores=[]
    for ids,lab,prior in [(pos[:,:1],[1],None),(pos[:,:3],[1,1,1],None),
                          (torch.cat([pos[:,:1],neg],1),[1,0,0],None),(pos[:,:1],[1],dense)]:
        m=decode(model.predictor,ids,lab,prior,native)
        scores.append(rank(m,p)[0])
    score=torch.cat(scores,1)
    best=score.argmax(1)
    pick=torch.cat(native,1)[torch.arange(len(p),device=p.device),best]
    return F.interpolate(pick[:,None].float(),size,mode="nearest")[:,0],score


def loadnets(root,keys=KEYS):
    prior=torch.load(root/"exp016_artifacts/r1/M1-0.pt",map_location="cpu",weights_only=True)
    nets=[]
    for key in keys:
        state=torch.load(root/f"exp018_artifacts/t1/{key}.pt",map_location="cpu",weights_only=True)
        if key=="D0-0":
            assert all(torch.equal(state[k],v) for k,v in prior.items())
        net=Head("M1")
        net.load_state_dict(state)
        nets.append(net.cuda().eval())
    return nets


@torch.inference_mode()
def run(out,job,keys=KEYS,sizes=SIZE,indices=None,part=None):
    root=out.parent.parent
    hist=root/"exp016_artifacts/full1/final"
    old=list(map(json.loads,(hist/f"{job}.jsonl").read_text().splitlines()))
    assert len(old)==sizes[job]
    torch.set_num_threads(1)
    model=build()
    nets=loadnets(root,keys)
    ref.make_deterministic(0)
    start=time.monotonic()
    path=out/f"{part or job}.partial"
    expected=range(len(old)) if indices is None else indices
    with path.open("x") as stream:
        for n,(i,ids,y,q,s,m,gf) in enumerate(ahead(batches(episodes(job,True,indices)))):
            assert i==expected[n]
            row=old[i]
            if job=="partimagenet:0" and gf is None:
                gf=row["scores"]["GF"]
            assert row["i"]==i and row["ids"]==ids and row["scores"]["GF"]==gf
            m=F.interpolate(m.cuda(),1024,mode="nearest")
            sm=F.adaptive_avg_pool2d(m,37).flatten(1)
            model.set_reference(s.cuda()[None],m.clone())
            model.set_target(q.cuda())
            x=F.normalize(torch.cat(model.extract_img_feats()).float(),dim=-1)
            model.extract_sam_feats()
            truth=y.cuda()
            logits=base(x)
            pred={}
            checks=[]
            for j in range(0,len(nets),2):
                p=torch.cat([net(x,sm,logits)[0] for net in nets[j:j+2]])
                hard,score=predict(model,p,y.shape[-2:])
                checks.append(torch.isfinite(score).all())
                pred.update(zip(keys[j:j+2],hard.split(1)))
            scores=counts(pred,truth)
            assert torch.stack(checks).all()
            assert scores["D0-0"]==row["scores"]["M1Mix"],(job,i,"D0 drift",scores["D0-0"],row["scores"]["M1Mix"])
            if n==0:
                for k,v in pred.items():
                    assert scores[k]==[a.tolist() for a in ref.Evaluator.classify_prediction(
                        v,{"query_mask":truth},device=q.device if q.is_cuda else truth.device)]
            scores["GF"]=gf
            print(json.dumps(dict(i=i,ids=ids,scores=scores)),file=stream,flush=True)
            model.clear()
            if n%50==0: print(job,n+1,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
    assert n+1==len(expected)
    info=dict(job=job,n=n+1,pid=os.getpid(),seconds=time.monotonic()-start,sha=ref.sha(path))
    path.with_suffix(".meta").write_text(json.dumps(info))
    path.rename(path.with_suffix(".jsonl"))
    print(info)


if __name__=="__main__":
    run(Path(sys.argv[1]),JOBS[int(sys.argv[2])])
