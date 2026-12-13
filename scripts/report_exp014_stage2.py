"""Validate all per-episode results before emitting stage 2 tables."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root=Path(sys.argv[1])
def rows(path):
    with path.open() as stream:
        return list(map(json.loads,stream))


def b2():
    data={}
    history={}
    for shard in (0,1):
        for r in rows(root/f'b1-{shard}.jsonl'):
            history[r['i'],r['slot']]=r
        items=rows(root/f'b2/{shard}.jsonl')
        assert len(items)==500
        for r in items:
            key=r['i'],r['slot']
            assert key not in data and key[0]%2==shard
            old=history[key]
            assert all(r[k]==old[k] for k in ('xy','pair','best'))
            assert r['single']['iou']==old['final'] and r['trace']['selection']==old['selection']
            assert r['region']['iou']+1e-6>=max(r['best'],r['single']['iou'])
            if r['xy']:
                assert len(r['quality'])==len(r['xy'])==len(r['multi_quality'])
                assert r['best4']==max(r['best'],r['best3'])
            data[key]=r
    assert len(history)==len(data)==1000
    for r in rows(root/'b2/smoke.jsonl'):
        other=data[r['i'],r['slot']]
        assert all(r[k]==other[k] for k in ['single','top','three','four','best','best3','region','trace'])
    order=sorted(data)
    items=[data[k] for k in order]
    def array(fn):
        return np.array([fn(r) for r in items]).reshape(500,2)
    wp=array(lambda r:r['pair'][2]==-1)[:,0]
    assert wp.sum()==250
    groups=[('整物',wp[:,None]&[True,False]),('配对部件',wp[:,None]&[False,True]),
            ('互换部件',np.broadcast_to(~wp[:,None],(500,2)))]
    part=groups[1][1]|groups[2][1]
    methods={'single':'单掩码原融合','three':'三选一再融合','four':'四选一再融合','top':'Selected Top-1',
             'best':'单池最佳','best3':'三池最佳','best4':'四池最佳','region':'区域最优'}
    v={k:array(lambda r:r[k] if k.startswith('best') else r[k]['iou']) for k in methods}
    def both(k):
        return v[k].min(1)>=.5
    def delta(k,ref,mask):
        a,b=both(k)[mask],both(ref)[mask]
        return f'{a.sum()}（+{sum(a&~b)} / −{sum(b&~a)}）'
    print('## B2 · 逐提示 IoU 与双成功\n')
    print('双成功列分母各 250。括号内为相对原融合的新增和丢失组数。前四行可直接推理，后四行使用查询真值，仅用于诊断。\n')
    print('|方法|整物|配对部件|互换部件|整物与部件|两部件|\n|---|---:|---:|---:|---:|---:|')
    for k,name in methods.items():
        scores='|'.join(f'{100*v[k][mask].mean():.2f}' for _,mask in groups)
        print(f"|{name}|{scores}|{delta(k,'single',wp)}|{delta(k,'single',~wp)}|")
    hit=np.array([history[k]['hits']>0 for k in order]).reshape(500,2)
    failure=(v['single']<.5)&part
    no_good=failure&(v['best']<.5)&hit
    lost=failure&(v['best']>=.5)
    assert no_good.sum()==311 and lost.sum()==181
    print('\n### 固定点位的覆盖与实际恢复\n')
    for pool,actual in [('best3','three'),('best4','four')]:
        print(f"- {methods[pool]}在 311 次中新增 {(no_good&(v[pool]>=.5)).sum()} 次，质量选择再融合实际恢复 {(no_good&(v[actual]>=.5)).sum()} 次。互换双端可选相对原 46 组为 {delta(pool,'best',~wp)}。")
    for n,key in [(3,'three'),(4,'four')]:
        def after_quality(r):
            if not r['xy']:
                return 0
            q=np.array(r['multi_quality'])
            iou=np.array(r['multi_ious'])
            if n==4:
                q=np.column_stack([r['quality'],q])
                iou=np.column_stack([r['ious'],iou])
            return iou[np.arange(len(q)),q.argmax(1)].max()
        available=array(after_quality)>=.5
        gain=no_good&(v['best'+str(n)]>=.5)
        print(f'- {n} 池新增的 {gain.sum()} 次中，逐点质量选择后仍有合格候选 {(gain&available).sum()} 次，最终达标 {(gain&(v[key]>=.5)).sum()} 次。质量选择后的候选中，互换双端均可选 {(available.all(1)&~wp).sum()} 组。')
    for name,mask in [('整物与部件',wp),('两部件',~wp)]:
        base=~both('single')&mask
        for ref,desc in [('best','排除原单池已可选组'),('single','全部原融合失败组')]:
            scope=base&~both(ref)
            a=scope&both('best4')
            b=scope&both('region')
            print(f'- {name}，{desc}，四池和区域均可恢复 {sum(a&b)}，仅四池 {sum(a&~b)}，仅区域 {sum(b&~a)}，均不可 {sum(scope&~a&~b)}。')
    print('\n### 181 次候选利用失败与 38 组互换丢失\n')
    keep=array(lambda r:r['used_best']>=.5)
    classified=array(lambda r:r['class_best']>=.5)
    fallback=array(lambda r:r['trace']['fallback'])
    pair=~wp&both('best')&~both('single')
    assert pair.sum()==38
    for name,mask in [('全部部件',lost),('38 组内失败端',pair[:,None]&lost)]:
        print(f'- {name}共 {mask.sum()} 次。实际集合不含合格候选 {(mask&~keep).sum()} 次，其中分类后已无合格 {(mask&~keep&~classified).sum()}，分类后仍有合格但最终排除 {(mask&~keep&classified).sum()}。入选后并集破坏 {(mask&keep).sum()} 次。回退标记 {(mask&fallback).sum()} 次，与前述分类重叠。Top-1 恢复 {(mask&(v["top"]>=.5)).sum()} 次。')
    excluded=(lost&~keep).any(1)
    union=(lost&keep).any(1)
    assert (pair&~(excluded|union)).sum()==0
    print(f'- 38 组中仅筛除 {sum(pair&excluded&~union)}，仅并集破坏 {sum(pair&union&~excluded)}，两者兼有 {sum(pair&union&excluded)}。Top-1 恢复 {sum(pair&both("top"))} 组。全部提示中回退 {fallback.sum()} 次。')
    saved=groups[0][1]&(v['best']<.5)&(v['single']>=.5)
    assert saved.sum()==33
    print('\n误纳为父内非目标误纳率，漏分为 1 − 目标召回率。数值均为百分比。\n')
    print('|方法|整物漏分|配对部件误纳 / 漏分|互换部件误纳 / 漏分|整物救回保留 / 33|\n|---|---:|---:|---:|---:|')
    for k in ('single','three','four','top','region'):
        leak=array(lambda r:r[k]['leak'])
        miss=array(lambda r:r[k]['miss'])
        cells=[f'{100*leak[m].mean():.2f} / {100*miss[m].mean():.2f}' for _,m in groups[1:]]
        print(f"|{methods[k]}|{100*miss[groups[0][1]].mean():.2f}|{'|'.join(cells)}|{sum(v[k][saved]>=.5)}|")
    print('\n### 区域碎片化与开销\n')
    print('|提示|区域数均值 / P50 / P95 / 最大|最优选区均值|区域面积 P50 / P95（像素）|单像素区占比|≤16 像素区数量 / 面积占比|\n|---|---:|---:|---:|---:|---:|')
    for name,mask in groups:
        subset=[r for r,m in zip(items,mask.ravel()) if m]
        sizes=np.array([s for r in subset for s in r['sizes']])
        n=np.array([len(r['sizes']) for r in subset])
        k=np.mean([r['k'] for r in subset])
        print(f'|{name}|{n.mean():.1f} / {np.median(n):g} / {np.percentile(n,95):.1f} / {n.max()}|{k:.1f}|{np.median(sizes):g} / {np.percentile(sizes,95):g}|{100*(sizes==1).mean():.1f}%|{100*(sizes<=16).mean():.1f}% / {100*sizes[sizes<=16].sum()/sizes.sum():.2f}%|')
    print('\nB2 同步时间按提示均值（ms），复用同一图像特征。')
    for k,name in [('base_time','单掩码与追踪'),('decode_time','额外三掩码与质量选择'),('three_time','三选一重放'),('four_time','四选一重放'),('region_time','区域划分与最优'),('seconds','联合诊断总计')]:
        print(f"- {name} {1000*array(lambda r:r[k]).mean():.1f}")
    print(f"- 进程峰值 allocated {max(r['peak'] for r in items)/2**30:.2f} GiB。")


def full():
    print('## C · 完整 1-shot 评测\n')
    print('|数据集|折|条数|类别|mIoU|FB-IoU|累计推理秒|进程峰值 GiB|\n|---|---:|---:|---:|---:|---:|---:|---:|')
    for name in ['pascal_part','paco_part','fss']:
        vals=[]
        for f in range(1 if name=='fss' else 4):
            path=root/'c2'/f'{name}:{f}.json'
            s=json.loads(path.read_text())
            log=path.with_suffix('.jsonl')
            assert hashlib.sha256(log.read_bytes()).hexdigest()==s['output_sha']
            records=rows(log)
            n=s['n']
            assert [r['i'] for r in records]==list(range(n))
            if f==0:
                for a,b in zip(rows(root/'c2'/('smoke-'+log.name)),records):
                    assert all(a[k]==b[k] for k in ['ids','inter','union'])
            inter,union=np.array(s['inter']),np.array(s['union'])
            assert abs(100*np.mean(inter[1]/np.maximum(1,union[1]))-s['miou'])<.001
            assert abs(50*sum(inter.sum(1)/union.sum(1))-s['fb'])<.001
            vals.append([n,len(s['classes']),s['miou'],s['fb'],s['seconds'],s['peak']/2**30])
            print(f"|{name}|{f}|{n}|{len(s['classes'])}|{s['miou']:.2f}|{s['fb']:.2f}|{s['seconds']:.0f}|{s['peak']/2**30:.2f}|")
        n,c,m,b,t,p=np.array(vals).T
        assert sum(n)==dict(pascal_part=8459,paco_part=10000,fss=2400)[name]
        if len(vals)>1:
            print(f'|{name}|等权|{sum(n):.0f}|—|{m.mean():.2f}|{b.mean():.2f}|{sum(t):.0f}|{max(p):.2f}|')


if __name__=='__main__':
    if 'b2' in sys.argv:
        b2()
    if 'full' in sys.argv:
        full()
