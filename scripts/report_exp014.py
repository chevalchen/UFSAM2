"""Validate paired results and emit a Markdown report to stdout."""
import json
from pathlib import Path
import sys

import numpy as np


root = Path(sys.argv[1])
history = root.parent / 'exp012_artifacts'
pairs = json.loads((history/'pilot_v1/val.json').read_text())['pairs']
assert len(pairs) == 500
rows = {}
for shard in range(2):
    for line in (root/f'b1-{shard}.jsonl').read_text().splitlines():
        r = json.loads(line)
        i, slot = r['i'], r['slot']
        assert i % 2 == shard and pairs[i] == r['pair']
        assert (i, slot) not in rows and slot in (0, 1)
        assert 0 <= r['hits'] <= r['n'] == len(r['xy']) == len(r['selection']) <= 128
        assert all(0 <= r[k] <= 1 for k in ('best','final','recall','leakage'))
        rows[i, slot] = r
assert len(rows) == 1000
for line in (root/'a1.jsonl').read_text().splitlines():
    smoke = json.loads(line)
    other = rows[smoke['i'],smoke['slot']]
    assert all(other[k] == smoke[k] for k in ('pair','xy','selection','best','final'))

def baseline(name):
    data = json.loads((history/name).read_text())
    assert [[r[k] for k in ('s','q','a','b')] for r in data] == pairs
    return np.array([r['ious'] for r in data])


def values(key):
    return np.array([[rows[i,j][key] for j in range(2)] for i in range(500)])


wp = np.array([p[2] == -1 for p in pairs])
assert wp.sum() == 250
final = values('final')
best = values('best')
models = {'EXP-008 Native': baseline('pilot_v1/native.json'),
          'EXP-012 Ordinary': baseline('ordinary_paired_v1/ordinary.json'),
          'GF-SAM + Small': final, '最佳单点（用真值选）': best}


def success(x):
    return x.min(1) >= .5


def rate(x):
    return f'{x.sum()}/250 ({100*x.mean():.1f}%)'


print("""
## B · 同组结果

IoU 以百分数计。最佳单点使用查询真值，仅供诊断，融合可能超过任一单点。

|方法|整物 IoU|部件 IoU|整物与部件双成功|两部件平均 IoU|两部件双成功|
|---|---:|---:|---:|---:|---:|""")
for name, x in models.items():
    w, p = 100*x[wp].mean(0)
    print(f'|{name}|{w:.2f}|{p:.2f}|{rate(success(x[wp]))}|{100*x[~wp].mean():.2f}|{rate(success(x[~wp]))}|')

print("""
|GF-SAM 相对基线|整物与部件新增 / 丢失|两部件新增 / 丢失|
|---|---:|---:|""")
for name in list(models)[:2]:
    changes = []
    for part in (wp, ~wp):
        a, b = success(models[name][part]), success(final[part])
        changes.append(f'{sum(b & ~a)} / {sum(a & ~b)}')
    print('|'+name+'|'+'|'.join(changes)+'|')

print("""
## 单提示诊断

点命中率按总命中点 / 总点数计算，至少一命中按提示统计。实际截整后的 xy 按 floor(xy × 518 / 1024) 查真值。父内误纳为误纳的父物非目标像素占全部父物非目标像素的比例。召回为交集占目标的比例。分母为零按 0 处理。除计数外均为百分数。

|提示|点命中率|至少一命中|最佳 IoU|融合 IoU|父内误纳|召回|定位 / 掩码 / 图筛选失败数|融合救回|
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for name, mask in [('整物',wp[:,None] & [True,False]),('配对部件',wp[:,None] & [False,True]),
                   ('互换部件',np.broadcast_to(~wp[:,None],final.shape))]:
    h, n = values('hits')[mask], values('n')[mask]
    f, b = final[mask], best[mask]
    fail = f < .5
    loc = sum(fail & (b < .5) & (h == 0))
    seg = sum(fail & (b < .5) & (h > 0))
    graph = sum(fail & (b >= .5))
    assert loc + seg + graph == fail.sum()
    leak = '—' if name == '整物' else f"{100*values('leakage')[mask].mean():.2f}"
    print(f'|{name}|{100*h.sum()/n.sum():.2f}|{100*(h>0).mean():.2f}|{100*b.mean():.2f}|{100*f.mean():.2f}|{leak}|{100*values("recall")[mask].mean():.2f}|{loc} / {seg} / {graph}|{sum(~fail & (b < .5))}|')

t = values('seconds')
print(f"""
失败指最终 IoU < 0.5。若最佳单点 ≥ 0.5，计为图筛选或融合损失。其余按有无命中分为掩码生成与定位失败。融合救回指所有单点均不达标但最终成功。空候选 {sum(r['n']==0 for r in rows.values())} 次。
同步计时含图像编码至最终融合，含首次推理，不含读图、模型加载、诊断和写盘。平均 {1000*t.mean():.1f} ms，P50 / P95 为 {1000*np.median(t):.1f} / {1000*np.percentile(t,95):.1f} ms，每卡折算 {1/t.mean():.2f} 提示/s，累计 {t.sum():.1f} 卡秒，单卡峰值 allocated {values('peak').max()/2**30:.2f} GiB。
""")

print("按组配对重采样 10,000 次（seed 0），双成功率差值与 95% 百分位区间如下，单位为百分点。父物或图片复用会使区间偏窄，仅作描述。\n")
rng = np.random.default_rng(0)
for part, label in [(wp, '整物与部件'), (~wp, '两部件')]:
    indices = rng.integers(250, size=(10000,250))
    for name in list(models)[:2]:
        diff = success(final[part]).astype(float)-success(models[name][part])
        lo, hi = np.percentile(100*diff[indices].mean(1), [2.5,97.5])
        print(f'- {label}相对 {name} 为 {100*diff.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]')
    eligible = success(best[part])
    print(f'- {label}双端均有合格单点的 {eligible.sum()} 组中，融合后保留 {sum(eligible & success(final[part]))} 组。')
