"""Four-connected membership regions, deterministic adjacent merges."""
import heapq,time,sys
from pathlib import Path
import numpy as np
from skimage.measure import label
from scipy import sparse,ndimage

GRID=np.arange(1369).reshape(37,37).repeat(14,0).repeat(14,1)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def edges(z):
    pairs=[]
    for a,b in [(z[:-1],z[1:]),(z[:,:-1],z[:,1:])]:
        v=(a!=b)&(a>=0)&(b>=0)
        pairs.append(np.sort(np.stack([a[v],b[v]],1),1))
    return np.unique(np.concatenate(pairs),axis=0,return_counts=True)


def compact(z):
    pos=z>=0
    ids,inv=np.unique(z[pos],return_inverse=True)
    out=np.full(z.shape,-1,np.int32)
    out[pos]=inv.ravel()
    return out,len(ids)


def graph(z,n):
    adj=[{} for _ in range(n)]
    links,lengths=edges(z)
    for (a,b),w in zip(links.tolist(),lengths.tolist()):
        adj[a][b]=adj[b][a]=w
    return adj


def attach(z):
    n=int(z.max())+1
    area=np.bincount(z[z>=0])
    adj=graph(z,n)
    parent=np.arange(n)
    for a in np.argsort(area,kind='stable'):
        if area[a]>16 or not adj[a]: continue
        b=max(adj[a],key=lambda j:(area[j]>16,adj[a][j],area[j],-j))
        merge(adj,a,b)
        parent[a]=b
        area[b]+=area[a]
    while np.any(parent!=parent[parent]): parent=parent[parent]
    return compact(np.r_[parent,-1][z])[0]


def merge(adj,a,b):
    del adj[b][a]
    for j,w in adj[a].items():
        if j==b: continue
        del adj[j][a]
        adj[j][b]=adj[b][j]=adj[b].get(j,0)+w
    adj[a].clear()


def pool(z,f,m):
    v=z>=0
    i=z[v]
    n=int(z.max())+1
    area=np.bincount(i,minlength=n)
    weights=sparse.csr_matrix((np.ones(len(i),np.float32),(i,GRID[v])),shape=(n,1369))
    vec=weights@f
    pix=np.flatnonzero(v)
    idx=sparse.csr_matrix((np.ones(len(i),np.float32),(i,pix)),shape=(n,z.size))
    mem=idx@m.reshape(len(m),z.size).T.astype(np.float32)
    return vec,mem,area


def compress(z,f,m,minimum):
    components,count=ndimage.label(z>=0)
    if count>=256:
        for limit in [256,128,64,32]:
            yield limit,components-1
            if limit==minimum:break
        return
    z=attach(z)
    vec,mem,area=pool(z,f,m)
    n=len(area)
    adj=graph(z,n)
    parent=np.arange(n)
    ver=np.zeros(n,int)
    heap=[]
    def add(i,js):
        if not js:return
        left=mem[i]/area[i]
        right=mem[js]/area[js,None]
        jac=np.minimum(left,right).sum(1)/np.maximum(1e-8,np.maximum(left,right).sum(1))
        cost=.25*(1-unit(vec[js])@unit(vec[i]))+.5*(1-jac)
        for j,d in zip(js,cost.tolist()):
            a,b=sorted((i,j))
            heapq.heappush(heap,(d,a,b,ver[a],ver[b]))
    if n>minimum:
        for i in range(n): add(i,[j for j in adj[i] if j>i])
    for limit in [256,128,64,32]:
        while n>limit and heap:
            _,b,a,vb,va=heapq.heappop(heap)
            if vb!=ver[b] or va!=ver[a]:continue
            merge(adj,a,b)
            ver[a]+=1
            ver[b]+=1
            parent[a]=b
            area[b]+=area[a]
            mem[b]+=mem[a]
            vec[b]+=vec[a]
            n-=1
            if n>limit or limit>minimum:add(b,list(adj[b]))
        while np.any(parent!=parent[parent]): parent=parent[parent]
        yield limit,compact(np.r_[parent,-1][z])[0]
        if limit==minimum:break


def initial(item):
    m=np.unpackbits(item['masks'],axis=0,count=len(item['xy'])).astype(bool)
    used=item['used']
    u=m[used].any(0)
    keys=item['masks'][:,u].T.copy()
    z=np.zeros(u.shape,np.int32)
    if u.any():
        z[u]=1+np.unique(keys.view(f'V{keys.shape[1]}'),return_inverse=True)[1].ravel()
    return label(z,connectivity=1).astype(np.int32)-1,m


def describe(z,features,item,m):
    s,f=features
    fg=item['support']
    ring=(ndimage.maximum_filter(fg,5)>0)*(1-fg)
    w=np.stack([fg,ring,1-fg-ring]).reshape(3,-1)
    valid=w.sum(1)>0
    proto=unit(w@s)
    sim=unit(f)@proto.T
    sim[:,~valid]=-1
    diff=sim[:,0]-sim[:,1:].max(1)
    used=item['used']
    vec,mem,area=pool(z,f,m)
    mem/=area[:,None]
    v=z>=0
    n=len(area)
    avg=np.bincount(z[v],weights=diff[GRID[v]],minlength=n)/area
    sims=unit(vec)@proto.T
    sims[:,~valid]=-1
    q=item['quality']
    qa=(mem@q)/np.maximum(mem.sum(1),1e-8)
    qm=np.where(mem>0,q,-1).max(1,initial=-1)
    cover=mem[:,used].mean(1) if len(used) else np.zeros(n)
    x=np.column_stack([sims,avg,area/z.size,cover,qa,qm,np.tile(valid,(n,1))])
    ij,length=edges(z)
    i,j=ij.T
    norm=np.bincount(ij.ravel(),weights=length.repeat(2),minlength=n)
    jac=np.minimum(mem[i],mem[j]).sum(1)/np.maximum(1e-8,np.maximum(mem[i],mem[j]).sum(1))
    cosine=(unit(vec[i])*unit(vec[j])).sum(1).clip(0,1)
    vote=(m[used].sum(0)*2>=max(1,len(used)))&v
    return dict(z=z,x=x.astype('f'),edge=ij.T.astype('int64'),frac=(length/np.maximum(norm[ij].T,1)).astype('f'),
                jac=(1-jac).astype('f'),cos=cosine.astype('f'),proto=proto,mem=mem,
                ok=bool(valid[0] and valid[1:].any()),vote=vote,pixel=v&(diff[GRID]>=0))


def oracle(z,gt):
    valid=z>=0
    area=np.bincount(z[valid])
    tp=np.bincount(z[valid],weights=gt[valid],minlength=len(area))
    order=np.argsort(-tp/area)
    return [len(area),float((np.cumsum(tp[order])/np.maximum(1,gt.sum()+np.cumsum((area-tp)[order]))).max(initial=0))]


def prepare(raw):
    with np.load(raw) as file:
        features=file['features']
        data={}
        for j in '01':
            item={k[1:]:file[k] for k in file if k.startswith(j)}
            t=time.monotonic()
            z,m=initial(item)
            gt=item['gt']
            curve=[oracle(z,gt)]
            for lim,y in compress(z,features[1],m,32):
                curve.append(oracle(y,gt))
                if lim==128:
                    d=describe(y,features,item,m)
            assert all(a[1]+1e-7>=b[1] for a,b in zip(curve,curve[1:]))
            d.update(gt=gt,curve=curve,region_seconds=time.monotonic()-t,base_seconds=item['seconds'],peak=item['peak'])
            data.update({j+k:v for k,v in d.items()})
        data['parent']=file['parent']
    return data


def worker(raw,dest):
    if dest.exists():return
    result=prepare(raw)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,**result)
    tmp.rename(dest)
    print(raw.stem,flush=True)


if __name__=='__main__':
    from multiprocessing import Pool
    root=Path(sys.argv[1])
    jobs=[(root/'raw'/f'{s}-{i}.npz',root/'regions'/f'{s}-{i}.npz') for s,n in [('val',500),('train',600)] for i in range(n)]
    with Pool(10) as pool:
        while jobs:
            ready=[p for p in jobs if p[0].exists()]
            pool.starmap(worker,ready,chunksize=1)
            jobs=[p for p in jobs if not p[1].exists()]
            if jobs and not ready: time.sleep(5)
