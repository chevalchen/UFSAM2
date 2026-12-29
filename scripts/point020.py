"""Single positive click at same location, no extra information."""
from scan020 import ROOT, U, scan, image, assess, frame, build_sam2, SAM2ImagePredictor
import numpy as np
import torch,sys,json,time
from pathlib import Path

def report(out,k,n,native,other=None):
    data=[]
    for i in range(n):
        with np.load(native/f'{k}{i}.npz') as a,np.load(out/f'{k}{i}.npz') as b:
            assert np.array_equal(a['row'],b['row'])
            x=dict(hit=a['hit'],part=a['row'][2:]!=-1,larger=a['ps']>a['area'],
                   native=a['native'].max(1),G7=np.take_along_axis(a['native'],a['score'].argmax(1)[:,None],1)[:,0])
            sources={'single':b['v']}
            if other:
                with np.load(other/f'{k}{i}.npz') as c:
                    v=c['val'][0]
                    sources.update(three=v[:,:10],dense=v[:,10:],both=v)
            for tag,y in sources.items():
                x[tag]=y[np.arange(len(y)),y[:,:,0].argmax(1),3]
                x['O_'+tag]=y[:,:,3].max(1)
            data.append(x)
    d={a:np.concatenate([z[a] for z in data]) for a in data[0]}
    def stats(ix):
        missing=ix & d['hit'] & (d['native']<.5)
        return dict(n=int(ix.sum()),missing=int(missing.sum()),methods={
            tag:[round(100*float(z[ix].mean()),3),int((missing & (z>=.5)).sum()),
                 int((ix & (d['native']>=.5) & (z<.5)).sum())]
            for tag,z in d.items() if z.dtype!=bool}) if ix.any() else None
    return {k:stats(v) for k,v in dict(part=d['part'],whole=~d['part'],
            larger=d['larger']&d['part'],fallback=~d['larger']&d['part']).items()}

@torch.inference_mode()
def main(out,prior,k):
    torch.set_num_threads(1)
    ds=json.loads((ROOT/f'exp018_artifacts/a1/{k}.json').read_text())
    model=build_sam2('configs/unsamv2_small.yaml',str(U),apply_postprocessing=False)
    pr=SAM2ImagePredictor(model.eval(),mask_threshold=-1,max_hole_area=0,max_sprinkle_area=0)
    start=time.monotonic()
    for i,row in enumerate(ds['rows']):
        with np.load(prior/f'{k}{i}.npz') as data:
            assert data['row'].tolist()==row
            p,sem,pos=[torch.from_numpy(data[a]).cuda() for a in ('p','sem','pos')]
        _,b,*cats=row
        q,gt=frame(ds['parents'][str(b)],cats,518)
        image(pr,q)
        xy=((torch.stack([pos%37,pos//37],-1).float()*14+7)*(1024/518)).round()
        z=scan(pr,xy[:,:1])
        v=assess(z,torch.stack(gt).bool(),p,sem,-1)
        assert torch.isfinite(v).all()
        with (out/f'{k}{i}.npz').open('xb') as f:
            np.savez(f,row=row,v=v.cpu().numpy())
        if i%25==0:print(i,round(time.monotonic()-start,2))
    print(json.dumps(report(out,k,len(ds['rows']),prior)))
    (out/(k+'.done')).touch()

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
