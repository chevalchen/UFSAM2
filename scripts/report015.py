"""Generate paired tables, verify official evaluator results and external manifests."""
import sys,json,hashlib
from pathlib import Path
import numpy as np

root=Path(sys.argv[1])
old=root.parent/'exp014_artifacts'
dev=root/'b1'
read=lambda p:json.loads(p.read_text())
r=read(dev/'results.json')
fmt=lambda v:' / '.join(f'{x:.2f}' for x in v)
ints=lambda v:' / '.join(map(str,v))


def tables():
    print('### A · 真值可达空间\n')
    print('|分区|整物 / 配对部件 / 互换部件 IoU|双成功组数|区域数 P50 / P95 / 最大|超预算提示|\n|---|---:|---:|---:|---:|')
    cov=np.array(read(root/'coverage.json'))[:,:,1]
    wp=np.array([a[2]==-1 for a in read(root.parent/'exp012_artifacts/pilot_v1/val.json')['pairs']])
    restricted=dict(iou=100*np.r_[cov[wp].mean(0),cov[~wp].mean()],both=[sum(cov[k].min(1)>=.5) for k in (wp,~wp)])
    for key,name in [('all','全部候选成员向量'),('inside','仅限 U'),('0','U 内再拆四连通')]+[(str(n),str(n)) for n in [256,128,64,32]]:
        x=restricted if key=='inside' else r['oracle'][key]
        print(f"|{name}|{fmt(x['iou'])}|{ints(x['both'])}|{fmt(x['counts']) if 'counts' in x else '—'}|{x['exceed'] if key.isdigit() and key!='0' else '—'}|")
    print('\n### B · 开发集结果\n')
    print('|方法|整物 / 配对部件 / 互换部件 IoU|整物与部件双成功（新增 / 丢失）|两部件双成功（新增 / 丢失）|恢复 142 / 38 / 保留 33|新失败提示（整 / 配 / 换）|缓存后 ms|\n|---|---:|---:|---:|---:|---:|---:|')
    for k,x in r['metrics'].items():
        cells='|'.join(f'{n} (+{len(a)} / −{len(b)})' for n,(a,b) in zip(x['both'],x['changes']))
        print(f"|{k}|{fmt(x['iou'])}|{cells}|{ints(x['recover'])}|{ints(x['broken'])}|{x['ms']:.3f}|")
    print('\n|方法|总误纳 / 漏分|父内误纳（配 / 换）|漏分（整 / 配 / 换）|独有区响应（整部 / 两部）|\n|---|---:|---:|---:|---:|')
    for k,x in r['metrics'].items():
        print(f"|{k}|{fmt([x['fp'],x['fn']])}|{fmt(x['leak'])}|{fmt(x['miss'])}|{fmt(x['response'])}|")


def external():
    print('### C · 完整 1-shot\n')
    print('|数据集与折|条数|原版 mIoU / FB-IoU|B2|B2 变化|M2|M2 变化|\n|---|---:|---:|---:|---:|---:|---:|')
    entries={}
    def show(name,n,x):
        print(f'|{name}|{n}|{fmt(x[0])}|{fmt(x[1])}|{fmt(x[1]-x[0])}|{fmt(x[2])}|{fmt(x[2]-x[0])}|')
    total=0
    for name in ('pascal_part','paco_part','fss'):
        results=[]
        n=0
        for f in range(1 if name=='fss' else 4):
            job=name+':'+str(f)
            path=root/'c1'/(job+'.json')
            log=path.with_suffix('.jsonl')
            s=read(path)
            entries[job]=s
            baseline=read(old/'c2'/path.name)
            assert s['sha']==hashlib.sha256(log.read_bytes()).hexdigest()
            assert s['n']==baseline['n'] and s['digest']==baseline['digest']
            data=list(map(json.loads,log.read_text().splitlines()))
            assert [a['i'] for a in data]==list(range(s['n']))
            assert hashlib.sha256(json.dumps([a['ids'] for a in data]).encode()).hexdigest()==s['digest']
            if f==0:assert all(set(a['scores'])==set(r['metrics']) for a in data[:100])
            values=[[baseline['miou'],baseline['fb']]]
            for k in ('B2','M2'):
                v=s['results'][k]
                a,b=np.array(v['inter']),np.array(v['union'])
                assert abs(100*(a[1]/np.maximum(1,b[1])).mean()-v['miou'])<1e-3
                assert abs(50*(a.sum(1)/b.sum(1)).sum()-v['fb'])<1e-3
                values.append([v['miou'],v['fb']])
            results.append(np.array(values))
            n+=s['n']
            show(job,s['n'],results[-1])
        if len(results)>1:show(name+' 等权',n,np.mean(results,0))
        total+=n
    assert total==20859
    print(f"\n共 {total} 条共享候选，冻结推理累计 {sum(x['base'] for x in entries.values()):.1f} 进程秒，区域构建累计 {sum(x['region'] for x in entries.values()):.1f} CPU 任务秒，单进程峰值 allocated {max(x['peak'] for x in entries.values())/2**30:.2f} GiB，原型无效 {sum(x['invalid'] for x in entries.values())} 次。")
    for k in ('B2','M2'):
        ms=sum(x['n']*x['results'][k]['ms'] for x in entries.values())/total
        print(f'{k} 外测后处理平均 {ms:.3f} ms。')
    (root/'c1/verified.json').write_text(json.dumps(entries))


if __name__=='__main__':
    tables()
    if 'full' in sys.argv:external()
