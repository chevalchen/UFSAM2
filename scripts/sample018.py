"""Construct fixed PACO task banks without consulting any test scores."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json,random,sys,zipfile
from exp012_pairs import ROOT,DATA

rng=random.Random(180)
out=Path(sys.argv[1])
old=ROOT.parent/'exp016_artifacts/cache1'
oldpairs=json.loads((old/'inputs.json').read_text())['pairs']
test={int(Path(p).stem) for f in (ROOT.parent/'exp014_artifacts/c2').glob('paco_part:*.jsonl')
      for line in f.open() for ids in [json.loads(line)['ids']] for p in [ids['query'],*ids['supports']]}
assert len(test)==1760
stats={}
used_images={}


def index(split,exclude):
    with zipfile.ZipFile(ROOT/'raw/verified.zip') as z:
        d=json.loads(z.read(f'paco_lvis_v1_{split}.json'))
    names={v['id']:v['name'] for v in d['categories']}
    imgs={v['id']:'/'.join(Path(v['coco_url']).parts[-2:]) for v in d['images']}
    eligible={i for i,p in imgs.items() if i not in exclude and DATA.joinpath(p).is_file()}
    parents={}
    for a in d['annotations']:
        i,c=a['image_id'],a['category_id']
        if i in eligible and a['area'] and ':' not in names[c]:
            parents[a['id']]=dict(image=i,path=imgs[i],category=c,box=a['bbox'],mask=a['segmentation'],parts={})
    for a in d['annotations']:
        p=parents.get(a.get('obj_ann_id'))
        c=a['category_id']
        if p and a['area'] and ':' in names[c]:
            assert p['image']==a['image_id'] and names[c].split(':')[0]==names[p['category']]
            p['parts'].setdefault(c,[]).append(a['segmentation'])
    return parents,set(imgs)


class Pool:
    def __init__(self,parents,allowed=None):
        self.p=parents
        idx=defaultdict(lambda:defaultdict(list))
        self.parent={}
        for pid,v in parents.items():
            im=v['image']
            if allowed is not None and im not in allowed: continue
            keys=sorted(v['parts'])
            if not keys: continue
            idx[-1,v['category']][im].append(pid)
            for k in keys:
                self.parent[k]=v['category']
                idx[k,][im].append(pid)
            for key in combinations(keys,2):
                idx[key][im].append(pid)
        self.by={k:v for k,v in idx.items() if len(v)>1}
        self.images={k:list(v) for k,v in self.by.items()}
        self.cats=sorted(k[0] for k in self.by if len(k)==1)
        self.mates=defaultdict(list)
        for key in self.by:
            if len(key)==2 and key[0]!=-1:
                a,b=key
                self.mates[a].append(b)
                self.mates[b].append(a)

    def draw(self,key,targets):
        a,b=rng.sample(self.images[key],2)
        return [rng.choice(self.by[key][i]) for i in (a,b)]+list(targets)

    def independent(self,rows):
        return [self.draw((c,) if c!=-1 else (-1,self.p[r[0]]['category']),[c])
                for r in rows for c in r[2:]]

    def weights(self,cats,joint):
        w={c:len(self.images[c,])**.5 for c in cats}
        sums=Counter()
        for c in cats: sums[self.parent[c]]+=w[c]
        return [w[c]/sums[self.parent[c]] if joint else w[c] for c in cats]

    def schedule(self,cats,n,mode):
        cats=sorted(cats)
        if mode=='uniform':
            bank=cats*(n//len(cats))+rng.sample(cats,n%len(cats))
        elif mode=='parent':
            groups=defaultdict(list)
            for c in cats: groups[self.parent[c]].append(c)
            bank=[rng.choice(groups[p]) for p in self.schedule(groups,n,'uniform')]
        else:
            assert len(cats)<=n
            bank=cats+rng.choices(cats,weights=self.weights(cats,mode=='joint'),k=n-len(cats))
        rng.shuffle(bank)
        return bank

    def paired(self,n,mode):
        rows=[]
        for c in self.schedule(self.cats,n,mode):
            rows.append(self.draw((c,),[-1,c]))
        for c in self.schedule(self.mates,n,mode):
            b=rng.choice(self.mates[c])
            key=tuple(sorted((b,c)))
            rows.append(self.draw(key,key))
        return rows


def save(name,rows,p):
    ids={k for r in rows for k in r[:2]}
    imgs={p[k]['image'] for k in ids}
    assert imgs.isdisjoint(test)
    used_images[name]=imgs
    targets=Counter()
    parents=Counter()
    for a,b,*cs in rows:
        assert p[a]['image']!=p[b]['image'] and p[a]['category']==p[b]['category']
        for c in cs:
            assert c==-1 or (c in p[a]['parts'] and c in p[b]['parts'])
            targets[c]+=1
            parents[p[a]['category']]+=1
    part=targets.copy()
    whole=part.pop(-1,0)
    stats[name]=dict(rows=len(rows),images=len(imgs),whole=whole,parts=sum(part.values()),
        classes=len(part),parents=len(parents),rare=sum(v<=2 for v in part.values()),
        maxfreq=max(part.values()),unique_pairs=len({tuple(r[:2]) for r in rows}),
        targets=dict(targets),parent_counts=dict(parents))
    print(name,{k:v for k,v in stats[name].items() if not isinstance(v,dict)},flush=True)
    if name.startswith('D'):
        assert sum(targets.values())==2400 and whole==(0 if name=='D3' else 600)
    (out/f'{name}.json').write_text(json.dumps(dict(rows=rows,parents={k:p[k] for k in sorted(ids)})))


va,allval=index('val',test)
save('A',oldpairs['val'],va)
available=sorted({p['image'] for p in va.values() if p['parts']}-used_images['A'])
rng.shuffle(available)
sub=[Pool(va,set(available[i::3])) for i in range(3)]
save('B',sub[0].paired(500,'parent'),va)
save('C',[sub[1].draw((c,),[c]) for c in sub[1].schedule(sub[1].cats,2000,'uniform')],va)
p,_=index('train',test|allval)
bank=Pool(p)
orig=oldpairs['train']+oldpairs['siblings']
save('D0',orig,p)
single=[[r[0],r[1],c] for r in orig for c in r[2:]]
save('D1',single,p)
d2=bank.independent(orig)
save('D2',d2,p)
base=[r for r in d2 if r[2]!=-1]
save('D3',base+bank.independent(rng.sample(base,600)),p)
cats=sorted({r[2] for r in base})
assert len(cats)==301 and len(bank.cats)==449
hold=sorted((set(sub[2].cats)&set(bank.cats))-set(cats))
assert hold
save('H',[sub[2].draw((c,),[c]) for c in sub[2].schedule(hold,400,'uniform')],va)
for name,classes,mode in [('D4a',cats,'sqrt'),('D4b',bank.cats,'sqrt'),('D5',bank.cats,'joint'),
                          ('D4h',sorted(set(bank.cats)-set(hold)),'sqrt')]:
    rows=[r for r in d2 if r[2]==-1]+[bank.draw((k,),[k]) for k in bank.schedule(classes,1800,mode)]
    save(name,rows,p)
for name,mode in [('D6','sqrt'),('D7','joint')]:
    rows=bank.paired(600,mode)
    save(name,rows,p)
    save(name+'i',bank.independent(rows),p)
    for k in ('targets','parent_counts'): assert stats[name][k]==stats[name+'i'][k]
for k in ('D1','D2'):
    for j in ('targets','parent_counts'): assert stats[k][j]==stats['D0'][j]
for a,b in combinations('ABCH',2): assert not used_images[a]&used_images[b]
for k in ('D0','D1','D2','D3','D4a','D4h'): assert set(hold).isdisjoint(stats[k]['targets'])
(out/'audit.json').write_text(json.dumps(dict(arms=stats,hold=hold,seed=180)))
