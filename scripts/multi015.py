import sys,time,json
from pathlib import Path
import run_exp014 as b
from run_exp014 import torch,np,F,ROOT
from sam2.build_sam import build_sam2


def multi(p,xy):
    parts=[]
    for start in range(0,len(xy),16):
        x=torch.as_tensor(xy[start:start+16],device='cuda').float()
        masks,_,_=p._predict(x[:,None],torch.ones_like(x[:,:1],dtype=torch.int),multimask_output=True)
        parts.append(F.interpolate(masks.float(),(518,518),mode='nearest').flatten(0,1).bool().cpu().numpy())
    return np.concatenate(parts) if parts else np.empty((0,518,518),bool)


@torch.inference_mode()
def main(v):
    torch.manual_seed(0)
    p=b.Predictor(build_sam2('configs/sam2/sam2_hiera_s.yaml','/data6/chensq/SANSA/pretrain/sam2_hiera_small.pt',apply_postprocessing=False))
    ds=json.loads((ROOT/'pilot_v1/val.json').read_text())
    for i,(_,q,a,c) in enumerate(ds['pairs']):
        path=v/'multi'/f'{i}.npz'
        if path.exists():continue
        rgb,_=b.frame(ds['parents'][str(q)],(),518)
        p.set_image((rgb*255).byte().permute(1,2,0).numpy())
        with np.load(v.parent/f'raw/val-{i}.npz') as d:
            np.savez(path,**{j:np.packbits(multi(p,d[j+'xy']),axis=0) for j in '01'})
        print(i,time.time(),torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
