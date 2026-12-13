import heapq,sys,time
from pathlib import Path
from multiprocessing import Pool
from regions015 import *


def repair(z,f,m,weighted=True):
    z=attach(z)
    vec,mem,area=pool(z,f,m)
    n=len(area)
    adj=graph(z,n)
    comp,total=ndimage.label(z>=0)
    ids=np.zeros(n,int)
    ids[z[z>=0]]=comp[z>=0]
    count=np.bincount(ids,minlength=total+1)
    mass=np.bincount(comp.ravel())
    active=np.where(count>1)[0]
    budget=np.ones(total+1,int)
    if weighted and len(active):
        for _ in range(128-len(active)):
            budget[active[np.argmax(mass[active]/budget[active])]]+=1
    target=128+(count==1).sum()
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
    for i in range(n):add(i,[j for j in adj[i] if j>i])
    while heap and (weighted or n>target):
        _,b,a,vb,va=heapq.heappop(heap)
        if vb!=ver[b] or va!=ver[a]:continue
        k=ids[a]
        if weighted and count[k]<=budget[k]:continue
        merge(adj,a,b)
        ver[a]+=1
        ver[b]+=1
        parent[a]=b
        area[b]+=area[a]
        mem[b]+=mem[a]
        vec[b]+=vec[a]
        n-=1
        count[k]-=1
        add(b,list(adj[b]))
    while np.any(parent!=parent[parent]):parent=parent[parent]
    return compact(np.r_[parent,-1][z])[0]


def make(job):
    path,out=job
    if out.exists():return
    a={}
    with np.load(path) as d:
        feat=d['features']
        for j in '01':
            item={k[1:]:d[k] for k in d if k.startswith(j)}
            z,m=initial(item)
            for w in ([False,True] if path.name.startswith('val') else [True]):
                y=repair(z,feat[1],m,w)
                r=describe(y,feat,item,m)
                r['gt']=item['gt']
                r['oracle']=oracle(y,item['gt'])
                a.update({(j if w else 'a'+j)+k:v for k,v in r.items()})
    np.savez(out,**a)
    print(path.stem,flush=True)


if __name__=='__main__':
    v=Path(sys.argv[1])
    with Pool(8) as pool:
        pool.map(make,[(p,v/'regions'/p.name) for p in sorted((v.parent/'raw').glob('*.npz'))],chunksize=1)
