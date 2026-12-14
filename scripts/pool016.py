"""Exploratory fixed-point pool check on seed 0; oracle never selects a real prediction."""
import json
import sys
from pathlib import Path
from cache015 import base as gf, build, datasets, torch, np, grid, score, F
from train016 import Head, base, read, load


@torch.inference_mode()
def run(root,out):
    model=build()
    ds,_=datasets()
    rows=json.loads((root/'r1/dev-0.json').read_text())
    single=list(map(json.loads,(root/'r1/decode.jsonl').read_text().splitlines()))
    assert len(single)==len(rows)==len(ds['pairs'])==500
    nets={}
    for name in ('M1','M2','M4','M5','M7'):
        net=Head(name)
        net.load_state_dict(torch.load(root/f'r1/{name}-0.pt',weights_only=True,map_location='cpu'))
        nets[name]=net.cuda().eval()
    results=[]
    for i,(_,q,a,b) in enumerate(ds['pairs']):
        x,s,_,_=load(root/'cache1','val',i)
        x,s=x.cuda(),s[:2].cuda()
        logits=base(x)
        maps={'P1':read(logits.softmax(-1).expand(2,-1,-1),s)}
        maps.update({k:net(x,s,logits)[0] for k,net in nets.items()})
        idx=np.array([[int(y[4]) for y in rows[i][k]] for k in maps])
        p=torch.stack(list(maps.values())).flatten(0,1)
        np.testing.assert_array_equal(p.topk(5,-1).indices[:,0].cpu().numpy(),idx.ravel())
        query,targets=gf.frame(ds['parents'][str(q)],(a,b),518)
        model.set_target(query.cuda()[None])
        model.extract_sam_feats()
        pts=np.stack([idx.ravel()%37,idx.ravel()//37],-1)*14+7
        coords=torch.tensor(np.rint(pts*1024/518),device='cuda',dtype=torch.float32)[:,None]
        cand,quality=[],[]
        for multi in (False,True):
            m,v,_=model.predictor._predict(coords,torch.ones_like(coords[:,:,0],dtype=torch.int),
                                          multimask_output=multi,return_logits=False)
            cand.append(grid(m))
            quality.append(v)
        cand=torch.cat(cand,1)
        quality=torch.cat(quality,1)
        assert cand.shape==(len(p),4,518,518)
        occ=F.avg_pool2d(cand.float(),14).flatten(2)
        dice=2*(occ*p[:,None]).sum(-1)/(occ.sum(-1)+p[:,None].sum(-1)).clamp_min(1e-6)
        pick=[quality.argmax(1),dice.argmax(1)]
        # Only now read query labels.
        truth=torch.stack(targets).bool().repeat(len(maps),1,1)
        ious=score(cand,truth[:,None])
        sel=[ious[:,0]]+[ious.gather(1,j[:,None])[:,0] for j in pick]+[ious.max(1).values]
        vals=torch.stack(sel,-1).reshape(len(maps),2,4).cpu().numpy()
        ref=np.array([single[i][k+'-0'] for k in maps])
        hits=np.array([[y[1] for y in rows[i][k]] for k in maps])
        results.append((a!=-1,vals,ref,hits))
        model.clear()
        if i%100==0: print(i,flush=True)
    stats={}
    for flag in (False,True):
        vals,ref,hits=map(np.stack,zip(*(r[1:] for r in results if r[0]==flag)))
        assert len(vals)==250
        np.savez(out/f'pool-{int(flag)}.npz',iou=vals,ref=ref,hit=hits)
        table={}
        for j,k in enumerate(maps):
            ok=(vals[:,j]>=.5).all(1)
            h=hits[:,j].all(1)
            table[k]=dict(success=ok.sum(0).tolist(),iou=(vals[:,j].mean((0,1))*100).round(3).tolist(),
                          hit=int(h.sum()),hit_success=ok[h].sum(0).tolist(),
                          changed=int(((ref[:,j]>=.5).all(1)!=ok[:,0]).sum()),
                          mean_abs_replay=float(np.abs(vals[:,j,:,0]-ref[:,j]).mean()))
        stats['parts' if flag else 'whole']=table
    (out/'summary.json').write_text(json.dumps(stats))
    print(stats)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
