"""EXP-018 seed 0 full PartImageNet and FSS replay with historical D0 check."""
import shutil
from full018 import Path, json, ref, run, sys
from finish018 import verify

PIN, FSS = "partimagenet:0", "fss:0"
sizes = {PIN: 14256, FSS: 2400}
keys = ["D0-0", "D1-0", "D2-0", "D3-0"]


def subset(j):
    return range(14256*j//7, 14256*(j+1)//7)


def finish(out):
    old = out.parent.parent/"exp016_artifacts/full1/final"
    hist = json.loads((old/"summary.json").read_text())["results"]
    merged = out/f"{PIN}.jsonl"
    with merged.open("xb") as dst:
        for j in range(7):
            src = out/f"pin-{j}.jsonl"
            meta = json.loads(src.with_suffix(".meta").read_text())
            assert ref.sha(src)==meta["sha"] and meta["n"]==len(subset(j))
            with src.open("rb") as f:
                shutil.copyfileobj(f, dst)
    merged.with_suffix(".meta").write_text(json.dumps(dict(sha=ref.sha(merged),n=sizes[PIN])))
    result = {}
    for job in sizes:
        scores = verify(out,job,old,keys,sizes)
        for metric in ("miou","fb"):
            for key,baseline in [("GF","GF"),("D0-0","M1Mix")]:
                assert abs(scores[metric][key]-hist[job.split(":")[0]][metric][baseline]) < 1e-4
        result[job] = scores
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__ == "__main__":
    out, arg = Path(sys.argv[1]), sys.argv[2]
    if arg=="finish":
        finish(out)
    elif arg=="7":
        run(out,FSS,keys,sizes)
    else:
        run(out,PIN,keys,sizes,subset(int(arg)),f"pin-{arg}")
