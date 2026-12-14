"""Shape, reversal, prompt independence, swap and legacy control checks."""
from verify017v2 import Quality,loss,flips,torch,getrow,targets,Path,sys
import edit017v2 as legacy


def smoke(cache):
    y=torch.tensor([[[1.,0.],[0.,1.]],[[0.,1.],[1.,0.]]],device='cuda')
    m=y[None].expand(2,2,-1,-1)
    t=targets(y,m)
    torch.testing.assert_close(t[...,2],torch.eye(2,device='cuda'))
    assert flips(t[None,...,2])[1].sum()==2
    assert not flips(t[:1,...,2].expand(2,-1)[None])[1].any()
    x,_,score=getrow(cache,'val',0,False)
    torch.testing.assert_close(x[...,9],score,atol=1e-5,rtol=1e-5)
    assert x.shape==(2,20,42)
    sizes=[]
    for v in range(1,5):
        net=Quality(v).cuda()
        sizes.append(sum(p.numel() for p in net.parameters()))
        p=net(x)[1]
        torch.testing.assert_close(net(x.flip(0))[1],p.flip(0))
        torch.testing.assert_close(net(x[:1])[1],p[:1])
        if v<=2:
            altered=x.clone()
            altered[...,22:]=0
            torch.testing.assert_close(net(altered)[1],p)
        cost=loss(net,x[None,:,:2],t[None])
        cost.backward()
        assert all(torch.isfinite(q.grad).all() for q in net.parameters())
    assert len(set(sizes))==1
    legacy.setup(cache.parent.parent,cache)
    assert len(legacy.edit(('val',0))[2])==2
    print('smoke',sizes)


if __name__=='__main__':
    smoke(Path(sys.argv[1]))
