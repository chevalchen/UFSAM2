"""Paired whole-mask and exclusive-region scoring on frozen SANSA candidates."""
import argparse
import json
import pickle
import subprocess
from pathlib import Path

from run_exp010 import (F, build_sansa, collect, fit, make_deterministic, native_metric,
                        np, torch, weighted_pool)

ROOT = Path("/data6/chensq/UFSAM2")
PILOT = ROOT / "exp010_artifacts/pilot_v3"
DATA = Path("/data6/chensq/datasets")
I, J = [0, 0, 1], [1, 2, 2]


def regions(backbone, logits, support):
    masks = logits > 0
    support = F.interpolate(support[:, None].float(), size=masks.shape[-2:], mode="nearest")[:, 0] > 0
    ring = (F.max_pool2d(support.float(), 33, 1, 16) > 0) & ~support
    ref = weighted_pool(backbone.get_current_feats_x16(0)[0], torch.cat((support, ring)))
    def describe(region):
        sims = weighted_pool(backbone.get_current_feats_x16(1)[0], region) @ ref.T
        return torch.column_stack((sims, region.float().mean((-2,-1)).sqrt()))
    return describe(masks[I] & ~masks[J]) - describe(masks[J] & ~masks[I])


def matrix(ds, mode):
    x = ds["features"][:, :, :7].astype(float)
    delta = x[:, I] - x[:, J]
    area = x[:, I, 1:2] + x[:, J, 1:2]
    extra = ds["regions"] if mode == "difference" else delta[:, :, [4,5,1]] * area
    return np.concatenate((delta, extra), axis=-1)


def learn(x, y, penalty):
    x = x.reshape(-1, x.shape[-1])
    scale = np.sqrt((x*x).mean(0)).clip(1e-6)
    x = x / scale
    return np.linalg.solve(x.T@x + len(x)*penalty*np.eye(x.shape[1]), x.T@y.ravel()) / scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    make_deterministic(0)
    model = build_sansa("small",[2,3],.8,device="cuda",sam2_checkpoint="/data6/chensq/SANSA/pretrain/sam2_hiera_small.pt").cuda().eval()
    adapter = torch.load(ROOT/"exp008_artifacts/train_v1/checkpoint0004.pth",map_location="cpu",weights_only=False)
    model.load_state_dict(adapter["model"],strict=False)
    model.audit_candidates = True
    original = model._forward_backbone
    def capture(*a, **kw):
        model.exp010_backbone = original(*a, **kw)
        return model.exp010_backbone
    model._forward_backbone = capture
    def cache(name, dataset, split, fold, indices, seed, forbidden=None):
        path = out / (name+".npz")
        if not path.exists():
            collect(model, DATA, dataset, split, fold, indices, seed, path, forbidden=forbidden, region_fn=regions)
        ds = dict(np.load(path))
        if (PILOT/path.name).exists():
            old = np.load(PILOT/path.name)
            for key in ("query","support","inter","union","native"):
                np.testing.assert_array_equal(ds[key],old[key])
        return ds
    with (DATA/"PACO-Part/paco/paco_part_val.pkl").open("rb") as f:
        val = pickle.load(f)
    excluded = {Path(next(iter(item.values()))).stem for group in val["cid2img"].values() for item in group}
    dev = np.load(PILOT/"paco_dev.npz")
    part = [cache(f"paco_train_f{i}","paco_part","train",i,range(1500),101+i,excluded) for i in (0,1)]
    test = {"paco_heldout":cache("paco_heldout","paco_part","val",1,range(1000),0,set(dev["query"])|set(dev["support"]))}
    for i in range(4):
        test[f"pascal_f{i}"] = cache(f"pascal_f{i}","pascal_part","val",i,range(250),0)
    test["fss"] = cache("fss","fss","val",0,[10*c+i for c in range(240) for i in (0,5)],0)
    common = {k:np.concatenate([p[k] for p in part]) for k in ("inter","union","features")}
    center,scale,w,b = fit(common,7)
    def choose(score, native):
        return np.where(score[np.arange(len(native)),native]==score.max(1),native,score.argmax(1))
    results = {}
    details = {}
    for name,d in test.items():
        area = choose(((d["features"][:,:,:7]-center)/scale)@w+b,d["native"])
        results[name] = {"native":native_metric(d,d["native"]), "B_area":native_metric(d,area)}
    def evaluate(route, train, tune):
        for mode in ("whole","difference"):
            def xy(group):
                x = np.concatenate([matrix(ds,mode) for ds in group])
                iou = np.concatenate([ds["inter"]/np.maximum(ds["union"],1) for ds in group])
                return x,iou[:,I]-iou[:,J]
            x,y = xy(train)
            penalties = [.01] if not tune else [.001,.01,.1]
            if tune:
                vx,vy = xy(tune)
                penalty = min(penalties,key=lambda p: np.mean((vx@learn(x,y,p)-vy)**2))
            else:
                penalty = penalties[0]
            head = learn(x,y,penalty)
            key = route+"_"+mode
            details[key] = dict(penalty=penalty,weights=head.tolist(),switches={})
            for name,d in test.items():
                a,b,c = (matrix(d,mode)@head).T
                chosen = choose(np.column_stack((a+b,c-a,-b-c)),d["native"])
                results[name][key] = native_metric(d,chosen)
                idx = np.arange(len(chosen))
                native = d["native"]
                tp = d["inter"][idx,chosen]-d["inter"][idx,native]
                fp = d["union"][idx,chosen]-d["union"][idx,native]
                details[key]["switches"][name] = [dict(row=int(i),query=str(d["query"][i]),support=str(d["support"][i]),delta_tp=int(tp[i]),delta_fp=int(fp[i])) for i in idx[chosen!=native]]
            (out/"summary.json").write_text(json.dumps(results,indent=2))
            (out/"diagnostics.json").write_text(json.dumps(details))
    evaluate("paco",part,[])
    obj = [cache("object_"+ds,ds,"train",-1,range(n),211) for ds,n in (("coco",1800),("ade20k",400))]
    tune = [cache("tune_"+ds,ds,"train",-1,range(n,n+m),212) for ds,n,m in (("coco",1800,360),("ade20k",400,80))]
    evaluate("object",obj,tune)
    print("COMPLETE",subprocess.check_output(["git","rev-parse","HEAD"],text=True),flush=True)


if __name__ == "__main__":
    main()
