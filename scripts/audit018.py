"""Read-only post-hoc checks, run in exp018_artifacts. Only formal shards."""
import json
from pathlib import Path
import numpy as np

summary=json.loads(Path("v1/summary.json").read_text())["results"]
arms="D0 D1 D2 D3 D4a D4b D5 D6 D6i D7 D7i D4h".split()
rng=np.random.default_rng(180)
out={}
for k in "ABCH":
    ds=json.loads(Path(f"a1/{k}.json").read_text())
    rows=np.array(ds["rows"])
    ids,area,pred=[],[],[]
    for j in range(6):
        for line in Path(f"v1/{k}-{j}.jsonl").read_text().splitlines():
            i,a,p=json.loads(line)
            assert i%6==j
            ids.append(i)
            area.append(a)
            pred.append(p)
    assert sorted(ids)==list(range(len(rows)))
    order=np.argsort(ids)
    v=np.array(pred)[order]
    y=np.array(area)[order]
    assert v.shape==(len(rows),36,len(rows[0])-2,5)
    assert (v[...,0]<=y[:,None]).all() and (v[...,1]>=y[:,None]).all()
    assert np.all((v[...,4]>=0)&(v[...,4]<16))
    hits=(v[...,2]>0).all(-1)
    reach=(v[...,3]>0).all(-1)
    iou=v[...,0]/np.maximum(1,v[...,1])
    success=(iou>=.5).all(-1)
    assert not np.any(success&~reach)
    unique=np.zeros(len(rows),bool)
    unique[np.unique(rows,axis=0,return_index=True)[1]]=True
    groups={"whole":rows[:,2]==-1,"swap":rows[:,2]!=-1} if k in "AB" else {"part":rows[:,2]!=-1}
    for key,idx in groups.items():
        g=k+"_"+key
        rec=[r for arm in arms for r in summary[g][arm]]
        for field,raw in [("success",success),("hit",hits),("reachable",reach)]:
            np.testing.assert_array_equal(raw[idx].sum(0),[r[field] for r in rec])
        np.testing.assert_allclose(iou[idx].mean(0)*100,[r["iou"] for r in rec])
        take=idx&unique
        block=out[g]=dict(n=int(take.sum()),empty=int((y[idx]==0).sum()))
        if key=="part":
            def macro(mask):
                totals=np.stack([v[mask&(rows[:,2]==c),:,0,:2].sum(0) for c in np.unique(rows[:,2])])
                return totals[...,0]*100/np.maximum(1,totals[...,1])
            cls=macro(idx)
            np.testing.assert_allclose(cls.mean(0),[r["part_macro"] for r in rec])
            metric=macro(take).mean(0)
            if k=="C":
                dif=cls.reshape(len(cls),12,3).mean(-1)
                dif=dif-dif[:,:1]
                wt=rng.multinomial(len(cls),np.ones(len(cls))/len(cls),size=10000)
                block["class_resampling_delta"]=np.round(np.percentile(wt@dif/len(cls),[2.5,97.5],axis=0).T,3).tolist()
        else:
            metric=success[take].sum(0)
            if g=="B_swap":
                for a,b in [("D1","D0"),("D2","D0"),("D6i","D6"),("D7","D7i")]:
                    val=success[idx].reshape(-1,12,3)
                    l,r=val[:,arms.index(a)],val[:,arms.index(b)]
                    block[a+"-"+b]=[(l&~r).sum(0).tolist(),(r&~l).sum(0).tolist()]
        block["unique_mean"]=metric.reshape(12,3).mean(1).round(4).tolist()
out["arms"]=arms
print(json.dumps(out))
