"""Train M1 only. Share frozen features between three independent initializations."""
import json,sys,time,hashlib
from pathlib import Path
from train016 import Head,seg,load,base,torch,np,F
from cache015 import build,base as gf

ARMS='D0 D1 D2 D3 D4a D4b D5 D6 D6i D7 D7i D4h'.split()
ROOT=Path('/data6/chensq/UFSAM2')
OLD=ROOT/'exp016_artifacts'
CACHE=OLD/'cache1'


@torch.no_grad()
def example(model,parents,row):
    a,b,*cats=row
    ref,s=gf.frame(parents[str(a)],cats,1024)
    q,t=gf.frame(parents[str(b)],cats,518)
    model.set_reference(ref.cuda()[None,None],s[0].clone()[None,None])
    model.set_target(q.cuda()[None])
    x=F.normalize(torch.cat(model.extract_img_feats()).float(),dim=-1)
    mask=F.adaptive_avg_pool2d(torch.stack(s)[:,None],37).flatten(1)
    return x,mask,torch.stack(t)


def fit(name,bank,out,model):
    data=json.loads((bank/f'{name}.json').read_text())
    n=len(data['rows'])
    assert n in (1200,2400)
    nets=[]
    for seed in range(3):
        torch.manual_seed(seed)
        net=Head('M1').cuda()
        nets.append((net,torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)))
    order=np.random.default_rng(0).permutation(n).reshape(1200,-1)
    losses=torch.zeros(3,device='cuda')
    empty=torch.zeros(2,device='cuda')
    start=time.monotonic()
    if name in ('D0','D1'):
        keys={p:h for h,p in (l.split() for l in (CACHE/'data.sha256').read_text().splitlines())}
    for step,indices in enumerate(order):
        tasks=[]
        for i in indices:
            if name in ('D0','D1'):
                idx=int(i) if name=='D0' else int(i)//2
                split='train' if idx<600 else 'siblings'
                path=f'data/{split}-{idx%600}.pt'
                assert hashlib.sha256((CACHE/path).read_bytes()).hexdigest()==keys[path]
                x,s,t,_=load(CACHE,split,idx%600)
                sl=slice(0,2) if name=='D0' else slice(i%2,i%2+1)
                x,s,t=x.cuda(),s[sl].cuda(),t[sl].cuda()
            else:
                x,s,y=example(model,data['parents'],data['rows'][i])
                model.clear()
                t=F.adaptive_avg_pool2d(y[:,None],37).flatten(1)
            empty+=torch.stack([(s.sum(-1)==0).sum(),(t.sum(-1)==0).sum()])
            tasks.append((x,s,t,base(x)))
        for j,(net,opt) in enumerate(nets):
            opt.zero_grad(set_to_none=True)
            loss=sum(seg(net(x,s,l)[0],t) for x,s,t,l in tasks)/len(tasks)
            loss.backward()
            opt.step()
            losses[j]+=loss.detach()
        if step%100==0 or step==1199:
            assert torch.isfinite(losses).all()
            print(name,step,round(time.monotonic()-start,1),(losses/(step+1)).tolist(),empty.tolist(),flush=True)
    for j,(net,_) in enumerate(nets):
        assert all(torch.isfinite(v).all() for v in net.parameters())
        if name=='D0' and j==0:
            prior=torch.load(OLD/'r1/M1-0.pt',map_location='cuda',weights_only=True)
            err=max(float((v-prior[k]).abs().max()) for k,v in net.state_dict().items())
            print('D0 parameter deviation',err,flush=True)
            assert err<1e-5
        torch.save(net.state_dict(),out/f'{name}-{j}.pt')
    (out/f'{name}.done').touch()


if __name__=='__main__':
    bank,out=map(Path,sys.argv[1:3])
    worker=int(sys.argv[3])
    torch.set_num_threads(1)
    model=build()
    for k in ARMS:
        try:
            (out/f'{k}.claim').touch(exist_ok=False)
        except FileExistsError:
            continue
        print('start',k,worker,flush=True)
        fit(k,bank,out,model)
