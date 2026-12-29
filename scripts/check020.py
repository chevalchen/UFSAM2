import numpy as np,json
report={}
for k in 'ABCH':
 d=np.load(k+'.npz');x=np.load('../t1/'+k+'.npz');p=np.load('picks-'+k+'.npz')
 y=d['val'][:,0,:,3];n=d['native'];j=np.arange(len(n));old=n[j,d['score'].argmax(1)]
 c=d['cat'];part=c!=-1;paths=d['pair']
 _,u=np.unique(np.array([f'{a}/{b}' for a,b in zip(c,paths)]),return_index=True)
 keep=part&np.isin(j,u);missing=(n.max(1)<.5)&part&d['hit']
 tags={'G7':old,**{t:y[j,x[t]] for t in ('area_two','response_two','curve_two','joint_two')},
       **{t:y[j,p[t][0]] for t in p.files}}
 for tag,(a,b) in json.load(open("results.json"))[k]["fixed"].items():
    if tag.startswith('fixed_'):
        v=d['val'][:,0,:,0]
        tags[tag]=y[j,np.where(v[:,a]>=v[:,b],a,b)]
 report[k]={}
 for name,z in tags.items():
    r=dict(unique_macro=round(100*float(np.mean([z[keep&(c==t)].mean() for t in np.unique(c[keep])])),4),
       recovered=int((missing&(z>=.5)).sum()),missing=int(missing.sum()))
    if k in 'AB':
        ix=part[::2]
        v=(z.reshape(-1,2)[ix]>=.5).all(1)
        orig=(old.reshape(-1,2)[ix]>=.5).all(1)
        r.update(gain=int((v&~orig).sum()),loss=int((~v&orig).sum()))
    report[k][name]=r
print('SPLIT')
print(json.dumps(report))
