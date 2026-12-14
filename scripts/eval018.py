"""Frozen MIX decoding on each development row. Reuse image embeddings across heads."""
from train018 import ROOT, OLD, ARMS, Head, example, base, torch, build, json, Path, sys, time
from exp016v2 import plan,decode,rank


def scores(predictor,p,y):
    pos,neg,dense,_,_=plan(p,torch.ones_like(p))
    m=torch.cat([decode(predictor,pos[:,:1],[1]),decode(predictor,pos[:,:3],[1,1,1]),
                 decode(predictor,torch.cat([pos[:,:1],neg],1),[1,0,0]),
                 decode(predictor,pos[:,:1],[1],dense)],1)
    choose=rank(m,p)[0].argmax(-1)
    j=torch.arange(len(p),device=p.device)
    y=y[j%len(y)].bool()
    tp=(m&y[:,None]).sum((-2,-1))
    union=(m|y[:,None]).sum((-2,-1))
    iou=tp/union.clamp_min(1)
    hit=y[j,pos[:,0]//37*14+7,pos[:,0]%37*14+7]
    return torch.stack([tp[j,choose],union[j,choose],hit,(iou.max(-1).values>=.5),choose],1)


def readnet(path):
    m=Head('M1')
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m.cuda().eval()


@torch.inference_mode()
def run(bank,out,weights,worker):
    model=build()
    smoke=worker<0
    if smoke:
        nets=[readnet(OLD/'r1/M1-0.pt')]*6
    else:
        nets=[readnet(weights/f'{k}-{j}.pt') for k in ARMS for j in range(3)]
    start=time.monotonic()
    for name in 'ABCH':
        ds=json.loads((bank/f'{name}.json').read_text())
        path=out/f'{name}-{worker}.jsonl'
        with path.open('x') as f:
            for i,row in enumerate(ds['rows']):
                if smoke and i>=2: break
                if not smoke and i%6!=worker: continue
                x,s,y=example(model,ds['parents'],row)
                model.extract_sam_feats()
                logits=base(x)
                result=[]
                for n in range(0,len(nets),6):
                    p=torch.cat([net(x,s,logits)[0] for net in nets[n:n+6]])
                    result.append(scores(model.predictor,p,y).reshape(-1,len(y),5))
                a=torch.cat(result).cpu()
                if smoke: assert torch.equal(a,a[:1].expand_as(a))
                print(json.dumps([i,y.sum((-2,-1)).int().cpu().tolist(),a.tolist()]),file=f,flush=True)
                model.clear()
                if smoke or i//6%25==0: print(name,i,round(time.monotonic()-start,1),torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
