"""Support evidence and candidate operations. No target inputs to proposals."""
import numpy as np
from scipy.ndimage import maximum_filter
from exp015_v2_probe import correspondence,project,soft_iou
from regions015 import unit


def iou(m,g):
    return np.count_nonzero(m&g)/max(1,np.count_nonzero(m|g))


def hierarchy(m,used,clip=False,random=False):
    u=m[used].any(0)
    if clip:m=m&u
    n=len(m)
    if not n:return []
    area=m.sum((1,2))
    pack=np.packbits(m.reshape(n,-1),1)
    keep=[]
    for a in np.argsort(area,kind='stable'):
        if area[a]<16 or (clip and area[a]>=.95*u.sum()):continue
        close=[b for b in keep if area[b]>=.95*area[a]]
        if close:
            inter=np.bitwise_count(pack[close]&pack[a]).sum(1)
            if np.any(inter>=.95*(area[a]+area[close]-inter)):continue
        keep.append(int(a))
    if not keep:return []
    arr=np.array(keep)
    out=[]
    rng=np.random.default_rng(0)
    for t,a in enumerate(keep):
        if random:
            b=int(rng.choice(arr))
            if a!=b:out.append((a,b,'random'))
            continue
        larger=arr[t+1:]
        larger=larger[area[larger]>=1.1*area[a]]
        root=u.sum()>=1.1*area[a] and np.count_nonzero(u&m[a])>=.95*area[a]
        parent=None
        for b in larger:
            if np.count_nonzero(m[a]&m[b])>=.95*area[a]:
                parent=int(b)
                break
        if parent is not None:out.append((a,parent,'local'))
        if root and (parent is None or not clip):out.append((a,-1,'root'))
        if not clip and parent is None:
            other=arr[arr!=a]
            if len(other):
                inter=np.bitwise_count(pack[other]&pack[a]).sum(1)
                ratios=inter/np.minimum(area[a],area[other])
                score=np.where(ratios<.95,inter/(area[a]+area[other]-inter),0)
                if score.max()>0:
                    b=int(other[score.argmax()])
                    out.extend([(a,b,'overlap'),(b,a,'overlap')])
    return out


def apply(m,u,state,op):
    a,b,kind,sign=op
    parent=u if b==-1 else m[b]
    delta=parent&~m[a]
    return state|delta if sign>0 else state&~delta


def actions(m,used,state,edges,plus=False,clip=False,cap=32):
    u=m[used].any(0)
    out=[]
    for sign in ([-1,1] if plus else [-1]):
        bins={}
        seen=set()
        for a,b,kind in edges:
            p=u if b==-1 else m[b]
            delta=(p&~m[a])&(~state if sign>0 else state)
            size=np.count_nonzero(delta)
            if not size:continue
            key=np.packbits(delta).tobytes()
            if not clip and key in seen:continue
            seen.add(key)
            bucket=0 if clip else int(np.log2(max(1,size)))
            priority=0 if clip else int(not ((a in used or b in used) and kind=='local'))
            bins.setdefault((priority,bucket),[]).append((-size,a,b,kind,sign))
        ranked=[]
        for (priority,bucket),items in bins.items():
            for rank,row in enumerate(sorted(items)):
                ranked.append((priority,rank,-bucket,row))
        out.extend([row[3][1:] for row in sorted(ranked)[:cap]])
    return out


def pool(m):
    return m.reshape(37,14,37,14).mean((1,3)).ravel().astype('f')


class Evidence:
    def __init__(self,f,s,mapping):
        self.f=f
        self.s=s.ravel().astype(float)
        self.mapping=mapping
        ring=(maximum_filter(s,5)>0)*(1-s)
        self.proto=unit(np.stack([s.ravel(),ring.ravel()])@f[0])
        w=np.stack([s,ring,1-s-ring]).reshape(3,-1)
        sim=unit(f[1])@unit(w@f[0]).T
        sim[:,w.sum(1)==0]=-1
        self.forward=sim[:,0]-sim[:,1:].max(1)

    def features(self,m,u,state,ops):
        base=project(state,self.mapping)
        score=soft_iou(base,self.s)
        common=[]
        change=[]
        geom=[]
        for a,b,kind,sign in ops:
            p=u if b==-1 else m[b]
            c=p&m[a]
            d=(p&~m[a])&(~state if sign>0 else state)
            common.append(pool(c))
            change.append(pool(d))
            back=project(d,self.mapping)
            gain=soft_iou(np.clip(base+sign*back,0,1),self.s)-score
            geom.append([d.mean(),d.sum()/max(1,state.sum()),c.sum()/max(1,m[a].sum()),sign,
                         np.dot(change[-1],self.forward)/max(1e-9,change[-1].sum()),state.mean(),score,gain])
        count=len(ops)
        common.append(pool(state))
        change.append(pool(state))
        geom.append([0,0,1,0,0,state.mean(),score,0])
        vec=unit(np.array(common+change)@self.f[1]).reshape(2,count+1,-1)
        return np.stack([*np.broadcast_to(self.proto[:,None],(2,count+1,1024)),*vec,
                         np.broadcast_to(vec[0,-1],vec[0].shape)],1),np.array(geom,'f')


def labels(m,u,state,ops,gt):
    inter=np.count_nonzero(state&gt)
    union=np.count_nonzero(state|gt)
    base=inter/max(1,union)
    rows=[]
    for op in ops:
        p=apply(m,u,state,op)
        d=p^state
        t=np.count_nonzero(d&gt)
        f=np.count_nonzero(d)-t
        new=(inter+op[-1]*t)/max(1,union+op[-1]*f)
        assert abs(new-iou(p,gt))<1e-10
        rows.append([new,t/(t+f),new-base])
    return np.array(rows+[[base,0,0]],'f')


def unpack(d,j):
    return np.unpackbits(d[j+'masks'],axis=0,count=len(d[j+'xy'])).astype(bool),d[j+'used']
