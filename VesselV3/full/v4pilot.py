from train import *
D=base/'vessel4'
D.mkdir(exist_ok=True)
def paths(k):return sorted(atlas.glob('train/*/'+k+'/*/masks/*.png'))
def read(p):
 with Image.open(p) as a:y=np.array(a)
 x=cv2.imread(str(p.parent.parent/'images'/(p.stem+'.jpg')))
 assert x.shape[:2]==y.shape
 return cv2.resize(x,(640,384),interpolation=3),cv2.resize(y,(640,384),interpolation=0)
keys=['aTSG2tm6baY','zQBHloIfhd8','rriqrf2Obv8','SbqubK1FX50','TJNzaGq4l1I','X2n2mJxEwKs']
def prep():
 global f
 ps=sum([paths(k) for k in keys[:3]],[])
 f=np.memmap(D/'ao.cache',mode='w+',shape=(len(ps),384,640,4),dtype='uint8')
 sets={};records=[]
 with ThreadPoolExecutor(5) as pool:
    for k in keys:
        sets[k]=[[],[]]
        for j in range(0,len(paths(k)),64):
            block=paths(k)[j:j+64]
            for p,(x,y) in zip(block,pool.map(read,block)):
                idx=len(records)
                n=int((y==10).sum());v=int((y==11).sum())
                if k in keys[:3]:
                    f[idx,:,:,:3]=x;f[idx,:,:,3]=(y==10).astype('uint8')
                    sets[k][int(n>0)].append(idx)
                role='train' if k in keys[:2] else 'val' if k==keys[2] else 'review'
                records.append([k,p.stem,n,v,role])
                if n or v:
                    sub=D/('cava_unspecified' if k in keys[4:] else 'seed_masks')/k
                    sub.mkdir(parents=True,exist_ok=True)
                    m=np.full(y.shape,255,np.uint8)
                    m[y==10]=1
                    m[y==11]=2 if k==keys[3] else 11
                    assert cv2.imwrite(str(sub/(p.stem+'.png')),m)
        print(k,len(sets[k][1]),len(sets[k][0]),flush=True)
 f.flush()
 with open(D/'index.csv','w',newline='') as h:
    w=csv.writer(h);w.writerow(['video','frame','ao','cava','ao_split']);w.writerows(records)
 return sets
def model():
 m=build();m.load_state_dict(torch.load('best.pt',map_location='cpu',weights_only=True));return m
def run():
 torch.manual_seed(47);random.seed(47)
 s=prep();m=model()
 opt=torch.optim.AdamW([{'params':m.enc.parameters(),'lr':2e-5},{'params':m.proj.parameters(),'lr':6e-5},{'params':m.head.parameters(),'lr':1e-4}])
 scale=torch.amp.GradScaler('cuda',init_scale=512)
 def predict(ids,aug):
    x,y=tensors(torch.from_numpy(f[ids]),aug)
    with torch.autocast('cuda'):z=m(x)
    z=z.float()
    return z[:,2]-torch.logsumexp(z[:,:2],1),y.float()
 @torch.no_grad()
 def val():
    m.eval();tp=p=g=neg=0
    ids=sum(s[keys[2]],[])
    for i in range(0,len(ids),8):
        z,y=predict(ids[i:i+8],False);q=z>0
        tp+=int((q*y).sum());p+=int(q.sum());g+=int(y.sum())
        neg+=int(((q.sum((1,2))>0)&(y.sum((1,2))==0)).sum())
    return [2*tp/max(1,p+g),tp/max(1,p),tp/max(1,g),neg]
 hist=[val()];print(0,hist[0],flush=True);best=hist[0][0]
 for ep in range(1,9):
    m.train()
    for mod in m.modules():
        if isinstance(mod,nn.BatchNorm2d):mod.eval()
    for j in range(128):
        ids=sum([random.sample(s[k][1],3)+random.sample(s[k][0],1) for k in keys[:2]],[])
        z,y=predict(ids,True);p=z.sigmoid()
        loss=F.binary_cross_entropy_with_logits(z,y,weight=1+3*y)+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
        opt.zero_grad(set_to_none=True);scale.scale(loss).backward();scale.unscale_(opt);nn.utils.clip_grad_norm_(m.parameters(),1);scale.step(opt);scale.update()
    r=val();hist.append(r);print(ep,r,flush=True)
    if r[0]>best:
        best=r[0];torch.save(m.state_dict(),D/'aorta_only.pt')
    (D/'ao_history.json').write_text(json.dumps(hist,indent=2))
if __name__=='__main__':run()
