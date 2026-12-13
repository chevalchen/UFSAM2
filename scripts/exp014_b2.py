"""Trace official graph decisions and assess fixed-point mask pools."""
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import run_exp014 as base
from run_exp014 import np, torch, F, Image, ROOT


def now():
    torch.cuda.synchronize()
    return time.monotonic()


def grid(m):
    return F.interpolate(m.float(), (518,518), mode='nearest').bool()


def score(m, gt):
    return (m & gt).sum((-2,-1))/(m | gt).sum((-2,-1)).clamp_min(1)


def stats(m, gt, parent):
    inside = parent & ~gt
    return dict(iou=float(score(m,gt)), leak=float((m & inside).sum()/inside.sum().clamp_min(1)),
                miss=float((~m & gt).sum()/gt.sum().clamp_min(1)))


def regions(m, gt):
    # One key per membership vector, including disconnected pixels.
    pixels = m.flatten(1).cpu().numpy()
    packed = np.packbits(pixels, axis=0).T.copy()
    valid = packed.any(1)
    mask = np.zeros(gt.numel(),bool)
    sizes = []
    count = 0
    if valid.any():
        keys = packed[valid].view(f'V{packed.shape[1]}').ravel()
        _, ids, sizes = np.unique(keys,return_inverse=True,return_counts=True)
        ids=ids.ravel()
        tp=np.bincount(ids,weights=gt.cpu().numpy().ravel()[valid])
        order=np.argsort(-tp/sizes,kind='stable')
        curve=np.cumsum(tp[order])/np.maximum(1,int(gt.sum())+np.cumsum((sizes-tp)[order]))
        count=int(np.argmax(np.r_[0.,curve]))
        use=np.zeros(len(tp),bool)
        use[order[:count]]=True
        mask[valid]=use[ids]
    result=torch.from_numpy(mask.reshape(518,518)).to(gt.device)
    assert score(result,gt)+1e-6 >= score(m,gt).max() if len(m) else not result.any()
    return result, list(map(int,sizes)), count


class Trace(base.Probe):
    def mask_cluster(self,*args):
        res=super().mask_cluster(*args)
        self.trace.update(weak=res[1].tolist(),strong=res[3].tolist())
        return res

    def cluster_classification(self,*args):
        res=super().cluster_classification(*args)
        self.trace.update(classified=res[1].tolist(),class_scores=res[3].tolist())
        return res

    def triplet_selection_b(self,masks,labels,selected,mean,coords,scores):
        result=super().triplet_selection_b(masks,labels,selected,mean,coords,scores)
        idx=torch.where(selected==1)[0]
        fallback=not bool(masks[idx].any())
        if fallback:
            # Upstream mutates scores on fallback.
            idx=scores.max(dim=0).indices.reshape(1)
        assert torch.equal(masks[idx].any(0),result[0].bool())
        self.trace.update(selection=selected.tolist(),fallback=fallback,used=idx.tolist())
        return result


def pools(model,xy,gt):
    quality,ious,three,four=[],[],[],[]
    for start in range(0,len(xy),16):
        x=torch.as_tensor(xy[start:start+16],device='cuda',dtype=torch.int).float()
        masks,q,_=model.predictor._predict(x[:,None],torch.ones_like(x[:,:1],dtype=torch.int),
                                           multimask_output=True,return_logits=False)
        quality.append(q)
        ious.append(score(grid(masks),gt))
        idx=torch.arange(len(q),device='cuda')
        best=q.argmax(1)
        tri=masks[idx,best][:,None]
        three.append(tri)
        one=model.single[start:start+len(q)]
        four.append(torch.where((model.q[start:start+len(q)]>=q.max(1).values)[:,None,None,None],one,tri))
    return three,four,torch.cat(quality),torch.cat(ious)


def panel(path,query,gt,outputs):
    rgb=F.interpolate(query[None],(518,518),mode='bilinear',align_corners=False)[0].permute(1,2,0)
    tiles=[]
    for m in outputs:
        color=torch.stack([m & ~gt,m & gt,gt & ~m],-1).float()
        tiles.append(torch.where((m|gt)[...,None],.42*rgb+.58*color,rgb))
    Image.fromarray((torch.cat(tiles,1)*255).byte().cpu().numpy()).save(path)


def episode(model,ref,src,query,target,parent,old,out):
    gt=target.bool()
    parent=parent.bool()
    torch.cuda.reset_peak_memory_stats()
    t=now()
    model.set_reference(ref[None,None],src[None,None])
    model.set_target(query[None])
    features=model.extract_sam_feats()
    semantic=model.extract_img_feats()
    quality=[]
    predict=model.predictor.predict_torch
    def collect(*a,**kw):
        ret=predict(*a,**kw)
        quality.append(ret[1][:,0])
        return ret
    model.trace=dict(used=[],fallback=False,selection=[])
    with patch.object(model,'extract_sam_feats',lambda: features), patch.object(model,'extract_img_feats',lambda: semantic):
        with patch.object(model.predictor,'predict_torch',collect):
            pred,(xy,sel)=model.predict()
        trace=model.trace
        final=grid(pred[None])[0,0]
        assert xy.astype(int).tolist()==old['xy'] and sel.tolist()==old['selection']
        assert float(score(final,gt))==old['final']
        r=dict(i=old['i'],slot=old['slot'],trace=trace,xy=old['xy'],pair=old['pair'],
               single=stats(final,gt,parent),base_time=now()-t)
        if len(xy):
            model.single=torch.cat(model.parts)
            model.q=torch.cat(quality)
            m=grid(model.single)[:,0]
            ious=score(m,gt)
            assert float(ious.max())==old['best']
            r.update(quality=model.q.tolist(),ious=ious.tolist(),best=float(ious.max()))
            used=trace['used']
            top_id=used[int(model.q[used].argmax())]
            top=m[top_id]
            r.update(top_id=top_id,top=stats(top,gt,parent))
            for stage,ids in [('class',np.flatnonzero(trace['classified']).tolist()),('used',used)]:
                r[stage+'_best']=float(ious[ids].max()) if ids else 0.
            start=now()
            three,four,q,mi=pools(model,xy,gt)
            r.update(multi_quality=q.tolist(),multi_ious=mi.tolist(),best3=float(mi.max()),
                     best4=max(old['best'],float(mi.max())),decode_time=now()-start)
            for name,parts in [('three',three),('four',four)]:
                start=now()
                model.trace={}
                with patch.object(model,'generate_sam_masks',lambda *args: parts):
                    actual,(points,_)=model.predict()
                assert np.array_equal(xy,points)
                r[name+'_time']=now()-start
                r[name]=stats(grid(actual[None])[0,0],gt,parent)
            del model.single,model.q
        else:
            assert old['best']==0
            m=final[None][:0]
            top=final
            r.update(best=0.,best3=0.,best4=0.,top=r['single'],three=r['single'],four=r['single'],
                     used_best=0.,class_best=0.,ious=[],quality=[],decode_time=0.,three_time=0.,four_time=0.)
    start=now()
    reg,sizes,k=regions(m,gt)
    r.update(region=stats(reg,gt,parent),sizes=sizes,k=k,region_time=now()-start,
             peak=torch.cuda.max_memory_allocated(),seconds=now()-t)
    assert r['region']['iou']+1e-6>=old['final']
    tag=None
    if old['best']>=.5>old['final']:
        tag='union' if r['used_best']>=.5 else 'excluded'
    elif old['final']>=.5>old['best']:
        tag='rescue'
    elif r['best4']>=.5>old['best']:
        tag='multi'
    if tag and len(m) and len(list(out.glob(tag+'-*.png')))<5:
        panel(out/f"{tag}-{r['i']}-{r['slot']}.png",query,gt,[m[ious.argmax()],final,top,reg])
    model.parts=[]
    model.clear()
    return r


@torch.inference_mode()
def main():
    out=Path(sys.argv[1])
    mode=sys.argv[2]
    torch.manual_seed(0)
    np.random.seed(0)
    ds=json.loads((ROOT/'pilot_v1/val.json').read_text())
    old={(r['i'],r['slot']):r for p in out.parent.glob('b1-*.jsonl') for r in map(json.loads,p.open())}
    assert len(old)==1000
    with patch.object(base,'Probe',Trace):
        model=base.build()
    path=out/(mode+'.jsonl')
    done=set()
    if path.exists():
        done={(r['i'],r['slot']) for r in map(json.loads,path.open())}
    with path.open('a') as stream:
        for i,(s,q,a,b) in enumerate(ds['pairs']):
            if mode=='smoke':
                if i not in (0,1,4,5) and all(old[i,j]['n'] for j in range(2)):
                    continue
            elif i%2!=int(mode):
                continue
            ref,sources=base.frame(ds['parents'][str(s)],(a,b),1024)
            query,(u,v,parent)=base.frame(ds['parents'][str(q)],(a,b,-1),518)
            ref,query=ref.cuda(),query.cuda()
            for j,(src,gt) in enumerate(zip(sources,(u,v))):
                if (i,j) in done:
                    continue
                row=episode(model,ref,src,query,gt,parent,old[i,j],out)
                print(json.dumps(row,allow_nan=False),file=stream,flush=True)
                if mode=='smoke' or i%10<2:
                    print(i,j,row['seconds'],row['peak'])
    if mode!='smoke':
        assert len(path.read_text().splitlines())==500


if __name__=='__main__':
    main()
