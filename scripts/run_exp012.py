"""Train and evaluate three 1-shot support-mask controls on frozen manifests."""
import argparse
import json
from pathlib import Path
from PIL import Image
from pycocotools import mask as masks
from torchvision import transforms
from run_exp010 import (F, build_prompt_dict, build_sansa, make_deterministic, np, torch)
from exp012_pairs import DATA

transform=transforms.Compose([transforms.Resize((518,518)),transforms.ToTensor(),
                              transforms.Normalize([.485,.456,.406],[.229,.224,.225])])


def frame(parent, classes):
    with Image.open(DATA/parent['path']) as im:
        x,y,w,h=parent['box']
        box=(max(0,int(x)),max(0,int(y)),min(im.width,int(np.ceil(x+w))),min(im.height,int(np.ceil(y+h))))
        rgb=transform(im.convert('RGB').crop(box))
    targets=[]
    for cat in classes:
        segments=[parent['mask']] if cat==-1 else parent['parts'][str(cat)]
        height,width=im.height,im.width
        rles=[]
        for seg in segments:
            if isinstance(seg,list):
                rles.extend(masks.frPyObjects(seg,height,width))
            else:
                rles.append(seg)
        rle=masks.merge(rles)
        m=Image.fromarray(masks.decode(rle)).crop(box).resize((518,518),Image.Resampling.NEAREST)
        targets.append(torch.from_numpy(np.array(m)).cuda().float())
    return rgb,targets


def run(model, ds, optimizer=None):
    rows=[]
    for i,(sid,qid,a,b) in enumerate(ds['pairs']):
        s,sm=frame(ds['parents'][str(sid)],(a,b))
        q,qm=frame(ds['parents'][str(qid)],(a,b))
        imgs=torch.stack([s,q])[None].cuda()
        if optimizer: optimizer.zero_grad()
        ious=[]
        for source,target in zip(sm,qm):
            prompts=build_prompt_dict(source[None,None],'mask',1,False,'cuda')
            with torch.set_grad_enabled(optimizer is not None):
                pred=model(imgs,prompts)['pred_masks'][-1].float()
                if optimizer:
                    prob=pred.sigmoid()
                    loss=F.binary_cross_entropy_with_logits(pred,target)+1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
                    (loss/2).backward()
                hard=pred.detach()>0
                ious.append(float((hard*target).sum()/(hard.bool()|target.bool()).sum().clamp_min(1)))
        if optimizer: optimizer.step()
        def comparable(pair):
            sizes=[v.sum().item() for v in pair]
            return min(sizes)>0 and min(sizes)>=.8*max(sizes)
        rows.append(dict(s=sid,q=qid,a=a,b=b,ious=ious,similar=comparable(sm) and comparable(qm)))
        if i%100==0: print('train' if optimizer else 'eval',i+1,len(ds['pairs']),flush=True)
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('mode',choices=['native','adapter','tokens'])
    args=p.parse_args()
    make_deterministic(0)
    torch.set_num_threads(3)
    m=build_sansa('small',[2,3],.8,device='cuda',sam2_checkpoint='/data6/chensq/SANSA/pretrain/sam2_hiera_small.pt').cuda().eval()
    weights=torch.load('/data6/chensq/UFSAM2/exp008_artifacts/train_v1/checkpoint0004.pth',map_location='cpu',weights_only=False)['model']
    assert set(weights)=={n for n,_ in m.named_parameters() if 'adapter' in n}
    m.load_state_dict(weights,strict=False)
    if args.mode!='adapter': m.requires_grad_(False)
    if args.mode=='tokens':
        m.control_projection=torch.nn.Sequential(torch.nn.Linear(256,64),torch.nn.GELU(),torch.nn.Linear(64,256)).cuda()
    params=[p for p in m.parameters() if p.requires_grad]
    print('parameters',sum(p.numel() for p in params),flush=True)
    if params:
        run(m,json.loads((args.out/'train.json').read_text()),torch.optim.AdamW(params,lr=1e-4))
        torch.save({n:p.detach().cpu() for n,p in m.named_parameters() if p.requires_grad},args.out/f'{args.mode}.pth')
    rows=run(m,json.loads((args.out/'val.json').read_text()))
    (args.out/f'{args.mode}.json').write_text(json.dumps(rows))
    for name,group in [('whole-part',[r for r in rows if r['a']==-1]),('part-part',[r for r in rows if r['a']!=-1]),('similar',[r for r in rows if r['a']!=-1 and r['similar']])]:
        if group:
            v=np.array([r['ious'] for r in group])
            print(name,len(v),v.mean(0),np.mean(v.min(1)>=.5),flush=True)


if __name__=='__main__': main()
