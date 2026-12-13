import json,sys,time
from pathlib import Path
from multiprocessing import Pool
from learn015 import *
from scipy.ndimage import label
import exp015_v2_probe as probe


def models(v,seed,names):
    nets={}
    for k in names:
        net=Net()
        net.load_state_dict(torch.load(v/f'{k}-{seed}.pt',weights_only=True,map_location='cpu'))
        nets[k]=net.eval()
    return nets


@torch.no_grad()
def gains(net,k,inputs):
    x,g=inputs
    if k=='noRev':
        g=g.copy()
        g[:,-2:]=0
    p=net(torch.from_numpy(x),torch.from_numpy(g)).numpy()
    if k=='H2':return p[:-1]-p[-1]
    if k=='H4':return (.5-1/(1+np.exp(-p[:-1])))*(-g[:-1,3])
    return p[:-1]


def request(k):
    return 'pair' if k in ('plus','H6','random','shuffle','three','plus3','H63') else k


def choose(m,used,e,nets,k,edges=None,initial=None):
    u=m[used].any(0)
    state=u
    trace=[]
    visited={np.packbits(u).tobytes()}
    plus=k in ('plus','plus3','H6','H63')
    if edges is None:edges=hierarchy(m,used,k in ('H3r','H3f'))
    for step in range(3 if k in ('three','plus3','H63') else 1):
        if not step and initial is not None:
            ops,inputs=initial
        else:
            clip=k in ('H3r','H3f')
            ops=actions(m,used,state,edges,plus,clip,16 if clip else 32)
            if not ops:break
            inputs=e.features(m,u,state,ops)
        if not ops:break
        if k=='H3r':
            base=project(u,e.mapping)
            score=soft_iou(base,e.s)
            estimates=np.array([soft_iou(np.clip(base-project(u&~apply(m,u,u,op),e.mapping),0,1),e.s)-score for op in ops])
            if not e.s.sum():break
        elif k=='H3f':estimates=-inputs[1][:-1,4]
        else:estimates=gains(nets[request(k)],request(k),inputs)
        for t in np.argsort(-estimates,kind='stable'):
            if estimates[t]<=0:break
            new=apply(m,u,state,ops[t])
            key=np.packbits(new).tobytes()
            if key in visited:continue
            trace.append(ops[t])
            state=new
            visited.add(key)
            break
        else:break
        if len(trace)<=step:break
    return state,trace


def stats(p,u,gt,other,trace,seconds):
    unique=gt&~other
    opp=other&~gt
    return dict(iou=iou(p,gt),change=int((p^u).sum()),trace=trace,seconds=seconds,
                pos=float(p[unique].mean()) if unique.any() else None,
                neg=float(p[opp].mean()) if opp.any() else None)


def greedy(m,u,used,edges,gt,plus):
    state=u
    for _ in range(3):
        ops=actions(m,used,state,edges,plus)
        y=labels(m,u,state,ops,gt)[:,2]
        if y.max()<=0:break
        state=apply(m,u,state,ops[y.argmax()])
    return iou(state,gt)


def assess(job):
    v,i,seed,names=job
    path=v/f'e{seed}/{i}.json'
    if path.exists():return
    nets=models(v,seed,[k for k in names if k!="three"])
    rows=[]
    with np.load(v.parent/f'raw/val-{i}.npz') as d:
        f=d['features']
        mapping=correspondence(f)
        evidence=[Evidence(f,d[j+'support'],mapping) for j in '01']
        if not seed:
            with np.load(v.parent/f'raw/val-{(i+1)%500}.npz') as other:
                shuffled=[Evidence(f,other[j+'support'],mapping) for j in '01']
        for j in range(2):
            m,used=unpack(d,str(j))
            gt,other=[d[str(t)+'gt'] for t in [j,1-j]]
            u=m[used].any(0)
            e=evidence[j]
            row={'B0':stats(u,u,gt,other,[],0.)}
            assert abs(row['B0']['iou']-float(d[str(j)+'iou']))<1e-6
            def evaluate(pool,keys,clip=False,plus=False,random=False,tag=''):
                start=time.monotonic()
                edges=hierarchy(pool,used,clip)
                cap=16 if clip else 32
                ops=actions(pool,used,u,edges,plus,clip,cap)
                if random:
                    rng=np.random.default_rng(i*2+j)
                    pairs=[(int(a),int(b),'random') for a,b in rng.integers(0,max(1,len(pool)),(512,2)) if a!=b]
                    ops=actions(pool,used,u,pairs,cap=len(ops))
                inputs=e.features(pool,u,u,ops)
                shared=time.monotonic()-start
                for k in keys:
                    t=time.monotonic()
                    features=shuffled[j].features(pool,u,u,ops) if k=='shuffle' else inputs
                    p,tr=choose(pool,used,e,nets,k,edges,(ops,features))
                    row[k]=stats(p,u,gt,other,tr,time.monotonic()-t+shared)
                if seed or random:return
                y=labels(pool,u,u,ops,gt)
                full=actions(pool,used,u,edges,plus,clip,100000)
                before=labels(pool,u,u,full,gt)
                detail=[]
                for op,target in zip(ops,y):
                    p=apply(pool,u,u,op)
                    detail.append([*op,int((p^u).sum()),float(target[2])])
                diag=dict(full=len(full),edges=detail,pre=float(before[:,0].max()),best=float(y[:,0].max()))
                if not clip:diag['greedy']=greedy(pool,u,used,edges,gt,plus)
                if tag=='single' and ops:
                    alt=evidence[1-j].features(pool,u,u,ops)
                    alt_y=labels(pool,u,u,ops,other)[:-1,2]
                    opposite=y[:-1,2]*alt_y<0
                    for k in ['H5','pair']:
                        a=gains(nets[k],k,inputs)
                        b=gains(nets[k],k,alt)
                        diag[k]=[int(opposite.sum()),int(((a*y[:-1,2]>0)&(b*alt_y>0)&opposite).sum()),
                                 int((((a-b)*(y[:-1,2]-alt_y)>0)&opposite).sum())]
                if clip:
                    comp,n=label(gt)
                    for k in keys:
                        tr=row[k]['trace']
                        if tr:
                            p=apply(pool,u,u,tr[0])
                            row[k]['repeat_proxy']=bool(n>1 and any(not p[comp==h].any() and u[comp==h].any() for h in np.unique(comp[u&~p&gt])))
                row['oracle_'+tag]=diag
            evaluate(m,names,tag='single')
            if not seed:
                evaluate(m,['H3f','H3r'],clip=True,tag='probe')
                evaluate(m,['random'],random=True)
                evaluate(m,['shuffle','three'])
                evaluate(m,['plus','plus3'],plus=True,tag='plus')
                with np.load(v/f'multi/{i}.npz') as extra:
                    masks=np.unpackbits(extra[str(j)],axis=0,count=3*len(m)).astype(bool)
                evaluate(np.concatenate([m,masks]),['H6','H63'],plus=True,tag='multi')
            rows.append(row)
    path.write_text(json.dumps(rows,allow_nan=False))
    print(i,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    v=Path(sys.argv[1])
    with Pool(10) as pool:
        pool.map(assess,[(v,i,int(sys.argv[2]),sys.argv[3:]) for i in range(500)],chunksize=1)
