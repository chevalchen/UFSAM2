"""Same single point for original SAM2 and UnSAMv2. A-only follow-up."""
from run_exp014 import frame, build_sam2, SAM2ImagePredictor, torch, json
from exp016v2 import decode,rank
from pathlib import Path
import numpy as np,sys,time
E=Path('/data6/chensq/UFSAM2/exp020_artifacts')
@torch.inference_mode()
def main(o):
    torch.set_num_threads(1)
    m=build_sam2('configs/sam2/sam2_hiera_s.yaml','/data6/chensq/SANSA/pretrain/sam2_hiera_small.pt',apply_postprocessing=False)
    pr=SAM2ImagePredictor(m.eval())
    ds=json.loads((E.parent/'exp018_artifacts/a1/A.json').read_text())
    start=time.monotonic()
    results=[]
    for i,row in enumerate(ds['rows']):
        _,b,*cats=row
        q,t=frame(ds['parents'][str(b)],cats,518)
        pr.set_image((q.permute(1,2,0)*255).round().byte().numpy())
        with np.load(E/f'n2/data/A{i}.npz') as d,np.load(E/f'u1/A{i}.npz') as u:
            assert row==d['row'].tolist()==u['row'].tolist()
            p,pos=[torch.from_numpy(d[k]).cuda() for k in ['p','pos']]
            masks=decode(pr,pos[:,:1],[1])
            s=rank(masks,p)[0].cpu().numpy()
            y=torch.stack(t).bool()[:,None]
            v=((masks&y).sum((2,3))/(masks|y).sum((2,3)).clamp_min(1)).cpu().numpy()
            a=u['v']
            results.append((cats,d['hit'],d['native'],d['score'],v,s,a[:,:,3],a[:,:,0]))
        if i%50==0:print(i,round(time.monotonic()-start,2))
    c,hit,v,s,one,t,gra,h=[np.concatenate(z) for z in zip(*results)]
    np.savez(o/'rows.npz',cat=c,one=one,score=t,hit=hit)
    m={}
    for name,ys,ss in [('G7',v,s),('sam1',one,t),('gra4',gra[:,::3],h[:,::3]),('gra10',gra,h)]:
        for tag,y,q in [(name,ys,ss),('add_'+name,np.c_[v,ys],np.c_[s,ss])]:
            pred=y[np.arange(len(y)),q.argmax(1)]
            upper=y.max(1)
            r={}
            for key,ix in [('part',c>=0),('whole',c<0)]:
                miss=hit&ix&(v.max(1)<.5)
                r[key]=[100*float(z[ix].mean()) for z in (pred,upper)]+[int((miss&(z>=.5)).sum()) for z in (pred,upper)]
            for key,ix in [('swap',c[::2]>=0),('whole_part',c[::2]<0)]:
                r[key]=[int((z.reshape(-1,2)[ix]>=.5).all(1).sum()) for z in (pred,upper)]
            m[tag]=r
    part=(c>=0)&hit&(v.max(1)<.5)
    m['unique_single_rescue']={k:int((part&x).sum()) for k,x in {
        'sam_only':(one.max(1)>=.5)&(gra.max(1)<.5),'gra_only':(one.max(1)<.5)&(gra.max(1)>=.5),
        'both':(one.max(1)>=.5)&(gra.max(1)>=.5)}.items()}
    (o/'summary.json').write_text(json.dumps(m,indent=2))
    print('completed')
if __name__=='__main__':main(Path(sys.argv[1]))
