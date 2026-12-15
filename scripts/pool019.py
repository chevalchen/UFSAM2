"""Matched four-token SAM2 prompt pools, with common branches decoded once."""
from exp016v2 import plan, decode, rank, torch, F

POOLS = {0:('1',),1:('d45',),2:('1','2','3','4'),3:('12','13','123','1234'),
         4:('d25','d45','d60','d75'),5:('1','123','neg','d45')}


def prompts(p,groups):
    pos,neg,dense,rel,_ = plan(p,torch.ones_like(p))
    for k in dict.fromkeys(k for g in groups for k in POOLS[g]):
        if k=='neg':
            yield k,torch.cat([pos[:,:1],neg],1),[1,0,0],None
        elif k.startswith('d'):
            prior = dense if k=='d45' else F.interpolate(
                ((rel-int(k[1:])/100)*12).reshape(-1,1,37,37),256,mode='bilinear',align_corners=False)
            yield k,pos[:,:1],[1],prior
        else:
            yield k,pos[:,[int(j)-1 for j in k]],[1]*len(k),None


def pools(predictor,p,groups,size,truth=None):
    values,raw,oracle = {},{},{}
    for k,ids,lab,prior in prompts(p,groups):
        native = []
        grid = decode(predictor,ids,lab,prior,native)
        values[k] = rank(grid,p)[0]
        raw[k] = native[0]
        if truth is not None:
            # Labels used for retrospective diagnostics only.
            z = F.interpolate(raw[k].float(),size,mode='nearest').bool()
            i = (z & truth.bool()).sum((-2,-1))
            u = (z | truth.bool()).sum((-2,-1))
            oracle[k] = (i/u.clamp_min(1)).amax(1)
    rows = torch.arange(len(p),device=p.device)
    for g in groups:
        names = POOLS[g]
        scores = torch.cat([values[k] for k in names],1)
        pick = scores.argmax(1)
        chosen = torch.cat([raw[k] for k in names],1)[rows,pick]
        y = F.interpolate(chosen[:,None].float(),size,mode='nearest')[:,0]
        diag = torch.stack([oracle[k] for k in names],1) if oracle else None
        yield g,y,pick,scores,diag
