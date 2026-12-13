from results015v2 import *
import hashlib
info=read(v/'results.json')
data=info['results']
rows=collect(0)
fmt=lambda a:' / '.join(f'{x:.2f}' for x in a)
ints=lambda a:' / '.join(map(str,a))
print('### 开发集 · seed 0\n')
print('|方法|整物 / 配对部件 / 互换部件 IoU|整部双成功 (+/−)|互换双成功 (+/−)|恢复 142 / 38 / 保留 33 / 恢复 311 / 87|新失败提示|独有区响应|\n|---|---:|---:|---:|---:|---:|---:|')
for k,r in data.items():
    cell='|'.join(f'{n} (+{len(a)}/−{len(b)})' for n,(a,b) in zip(r['both'],r['changes']))
    print(f"|{k}|{fmt(r['iou'])}|{cell}|{ints(r['recover'])}|{len(r['new'])}|{fmt(r['response'])}|")
print('\n|版本|改变 / 正增益 / 负增益次数|操作率 %|正确干预率 %|全提示平均净增 pp|改变面积 %|决策 ms|\n|---|---:|---:|---:|---:|---:|---:|')
rep=read(v/'repair.json')
for k,r in data.items():
    a,p,n=r['op']
    area=[x[k]['change'] for x in (rep if k.startswith('R') else rows) if x[k]['change']]
    rate=f'{100*p/a:.2f}' if a else '—'
    print(f"|{k}|{ints(r['op'])}|{a/10:.1f}|{rate}|{r['net']:+.3f}|{100*np.mean(area or [0])/518**2:.2f}|{r['ms']:.1f}|")
print('\n### H1 与操作池诊断\n')
print('|池|无操作 / 被截断 / 可改善提示数|截断前单步|截断后单步|三步贪心|单步平均增益 pp|\n|---|---:|---:|---:|---:|---:|')
for k in ['probe','single','plus','multi']:
    r=info['oracle'][k]
    gain=np.mean([a['oracle_'+k]['best']-a['B0']['iou'] for a in rows])*100
    print(f"|{k}|{r['empty']} / {r['trim']} / {r['opportunity']}|{ints(r['pre']['both'])}|{ints(r['best']['both'])}|{ints(r['greedy']['both']) if k!='probe' else '—'}|{gain:.2f}|")
print('\n下表各格依次为动作数、有正收益的提示数、可由失败达标的提示数。按差集占图面积分桶，同一提示可出现在多桶。\n')
print('|池|根边|局部包含|交叠|<1%|1–10%|≥10%|\n|---|---:|---:|---:|---:|---:|---:|')
for k in ['probe','single','plus','multi']:
    print('|'+k+'|'+'|'.join(ints(info['oracle'][k][a]) for a in ['root','local','overlap','small','medium','large'])+'|')
for k in ['H3f','H3r']:
    print()
    for tag in ['root','local']:
        a=[x for x in rows if x[k]['trace'] and x[k]['trace'][0][2]==tag]
        print(f"- {k} {tag} 选中 {len(a)} 次，改善 {sum(x[k]['iou']>x['B0']['iou']+1e-7 for x in a)}，恶化 {sum(x[k]['iou']<x['B0']['iou']-1e-7 for x in a)}，删除完整真值连通块已有覆盖 {sum(x[k]['repeat_proxy'] for x in a)} 次。")
edits=[e for a in map(json.loads,(v/'val.jsonl').open()) for e in a['edits'] if abs(e['true_gain'])>1e-7]
print(f"\n反向重建在 {len(edits)} 个非零真实收益动作上的严格同号率为 {100*np.mean([e['true_gain']*e['support_gain']>0 for e in edits]):.2f}%。")
print('\n### 配对比较和种子复核\n')
success=lambda a,k:both(np.array([x[k]['iou'] for x in a]).reshape(500,2))
for k in ['pair','three','H3r']:
    for ref in ['H4','H5']:
        a,b=success(rows,k),success(rows,ref)
        print(f'- {k} 相对 {ref} 的整部和互换双成功新增 / 丢失分别为 '+ '、'.join(f'{sum(a&~b&g)} / {sum(~a&b&g)}' for g in [wp,~wp])+'。')
print('\n|种子|版本|三项 IoU|双成功|\n|---|---|---:|---:|')
info['seeds']={}
for seed in range(3):
    a=collect(seed)
    info['seeds'][seed]={}
    for k in ['H4','pair','three']:
        x=summary(a,k)
        info['seeds'][seed][k]=x
        print(f"|{seed}|{k}|{fmt(x['iou'])}|{ints(x['both'])}|")
if 'full' in sys.argv:
    print('\n### 完整 1-shot 外测\n')
    print('|任务|条数|B0|R0|H3r|三步 H5-pair|\n|---|---:|---:|---:|---:|---:|')
    info['full']={}
    for name in ['pascal_part','paco_part','fss']:
        group=[]
        n=0
        for f in range(1 if name=='fss' else 4):
            job=name+':'+str(f)
            s=read(v/f'full/{job}.json')
            info['full'][job]=s
            b=read(old/f'c2/{job}.json')
            log=v/f'full/{job}.jsonl'
            assert hashlib.sha256(log.read_bytes()).hexdigest()==s['sha']
            records=list(map(json.loads,log.open()))
            assert [r['i'] for r in records]==list(range(b['n']))
            assert hashlib.sha256(json.dumps([r['ids'] for r in records]).encode()).hexdigest()==b['digest']
            vals=[[b['miou'],b['fb']]]
            for k in ['R0','H3r','three']:
                r=s['results'][k]
                i,u=np.array(r['inter']),np.array(r['union'])
                assert abs((i[1]/np.maximum(u[1],1)).mean()*100-r['miou'])<.001
                assert abs((i.sum(1)/u.sum(1)).mean()*100-r['fb'])<.001
                vals.append([r['miou'],r['fb']])
            group.append(vals)
            n+=s['n']
            print(f"|{job}|{s['n']}|"+'|'.join(map(fmt,vals))+'|')
        if len(group)>1:print(f'|{name} 等权|{n}|'+ '|'.join(map(fmt,np.mean(group,0)))+'|')
    values=list(info['full'].values())
    print(f"\n峰值 allocated {max(s['peak'] for s in values)/2**30:.2f} GiB，冻结推理 {sum(s['base'] for s in values):.0f} 进程秒，共享对应计算 {sum(s['region'] for s in values):.0f} 任务秒。")
    for k in ['R0','H3r','three']:
        print(f"- {k} 平均决策 {sum(s['results'][k]['ms']*s['n'] for s in values)/20859:.1f} ms。")
    info['weights']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in v.glob('*.pt')}
    (v/'summary.json').write_text(json.dumps(info,separators=(',',':')))
