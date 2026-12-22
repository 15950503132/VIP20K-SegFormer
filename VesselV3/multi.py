from joint import *
import csv
target=base/'multi'
target.mkdir(exist_ok=True)
random.seed(36);torch.manual_seed(36)
a=[r for r in csv.DictReader(open(root.parent/'priority_frames.csv')) if r['status']=='paired']
hold='5YDMlxTl0k8'
def path(r):return root/'train'/'hemicolectomy'/r['video']/r['clip']/'masks'/('frame_%06d.png'%int(r['index']))
def positive(r):return any(int(r[i+'_pixels']) for i in ['vein','artery','cava','aorta'])
test=[path(r) for r in a if r['video']==hold and positive(r) and int(r['kidney_pixels'])]
assert len(test)==85
train=[]
for vid in ['6qb-oFqRjbE','SbqubK1FX50']:
    for flag,n in [(True,144),(False,48)]:
        train+=random.sample([path(r) for r in a if r['video']==vid and positive(r)==flag],n)
train+=choose('train','ZQmRKPkyB3Q',96)
assert all(hold not in str(p) for p in train)
(target/'split.json').write_text(json.dumps({k:[str(p.relative_to(root)) for p in v] for k,v in [('atlas_train',train),('atlas_holdout',test)]},indent=1))
pool=ThreadPoolExecutor(5)
m=model()
opt=torch.optim.AdamW([dict(params=m.enc.parameters(),lr=1e-5),dict(params=m.proj.parameters(),lr=3e-5),dict(params=m.head.parameters(),lr=1e-4)])
sc=torch.amp.GradScaler('cuda',init_scale=1024)
def truth(y):
    return ((y==2)|(y==11)|(y==15)|(y==37),(y==3)|(y==10))
def check():
    m.eval()
    totals=np.zeros((2,3))
    with torch.no_grad():
        for i in range(0,len(held),2):
            x,y=stack(held[i:i+2])
            with torch.autocast('cuda'):z=m(x)[:,:,::2,::2]
            for k,t in enumerate(truth(y)):
                q=(z[:,k]>0)&(y!=42)&(y!=255)
                totals[k]+=[int((q&t).sum()),int(q.sum()),int(t.sum())]
    return {name:dict(dice=2*t/max(1,p+g),tp=int(t),pred=int(p),gt=int(g)) for name,(t,p,g) in zip(['vein','artery'],totals)}
held=list(pool.map(load,test))
atlas=list(pool.map(load,train))
vipt=list(pool.map(load,sample('test',160)))
result={'v2_vip':score(m,vipt),'v2_holdout_vein':check()['vein']}
print(result,flush=True)
for ep in range(1,4):
    m.train()
    for l in m.modules():
        if isinstance(l,nn.BatchNorm2d): l.eval()
    random.shuffle(atlas)
    replay=list(pool.map(load,random.sample(spl['train'],240)))
    losses=[]
    for j in range(0,len(atlas),2):
        opt.zero_grad(set_to_none=True)
        for av,b in [(True,atlas[j:j+2]),(False,[replay[j//2]])]:
            x,y=augment(*stack(b))
            with torch.autocast('cuda'):z=m(x)[:,:,::2,::2].float()
            valid=(y!=42)&(y!=255)
            l=sum(loss(z[:,k],t,valid) for k,t in enumerate(truth(y)))/2 if av else loss(z[:,0],y==1,valid)
            assert torch.isfinite(l)
            sc.scale(l*.5).backward()
            losses.append(l.item())
        sc.unscale_(opt);nn.utils.clip_grad_norm_(m.parameters(),1.)
        sc.step(opt);sc.update()
    print(ep,np.mean(losses),flush=True)
torch.save(m.state_dict(),target/'epoch3.pt')
result.update(v3_vip=score(m,vipt),v3_holdout=check())
for vid in ('rclg8c8dQ1Q','EKQDBj7u0-c','s8k98gGeFf0'):
    result[vid]=score(m,list(pool.map(load,choose('test',vid,80))),True)
(target/'results.json').write_text(json.dumps(result,indent=2))
print(result)
