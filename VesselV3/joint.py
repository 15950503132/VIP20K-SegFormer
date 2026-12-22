import os
from pilot import base,checkpoint,root,choose,SegFormer
import torch,cv2,json,random,numpy as np,time
from torch import nn
from torch.nn import functional as F
from PIL import Image
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
dest=base/'joint'
dest.mkdir(exist_ok=True)
vip=Path(os.getenv('VIP_ROOT',base.parent/'data'/'archive'))
spl=json.load(open(checkpoint.parent/'split.json'))
cv2.setNumThreads(1)
def model():
    m=SegFormer()
    m.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    h=m.head[-1]
    m.head[-1]=nn.Conv2d(64,2,1)
    with torch.no_grad():
        m.head[-1].weight.copy_(h.weight.repeat(2,1,1,1))
        m.head[-1].bias.copy_(h.bias.repeat(2))
    return m.cuda()
def load(p):
    if isinstance(p,list):
        a,b=[vip/f for f in p]
        y=cv2.imdecode(np.fromfile(b,np.uint8),0)
        assert y.max()<=1
    else:
        a=p.parent.parent/'images'/p.with_suffix('.jpg').name
        with Image.open(p) as im:y=np.array(im)
        assert y.ndim==2
    x=cv2.imdecode(np.fromfile(a,np.uint8),1)
    assert x.shape[:2]==y.shape
    return cv2.resize(x,(640,384),interpolation=cv2.INTER_AREA),cv2.resize(y,(320,192),interpolation=0)
def stack(rows):
    x,y=zip(*rows)
    return torch.tensor(np.stack(x),device='cuda').permute(0,3,1,2).float()/127.5-1,torch.tensor(np.stack(y),device='cuda')
def loss(z,t,valid):
    t=t.float()
    prob=z.sigmoid()*valid
    ce=(F.binary_cross_entropy_with_logits(z,t,reduction='none')*valid).sum()/valid.sum().clamp(min=1)
    return ce+1-(2*(prob*t).sum()+1)/(prob.sum()+t.sum()+1)
def augment(x,y):
    a=random.uniform(-.42,.42)
    c,s=np.cos(a),np.sin(a)
    k=random.uniform(.77,1.25)
    mat=torch.tensor([[k*c,-k*s*.6,random.uniform(-.25,.25)],[k*s/.6,k*c,random.uniform(-.25,.25)]],dtype=x.dtype,device='cuda').repeat(len(x),1,1)
    if random.random()<.5:mat[:,0]*=-1
    x=F.grid_sample(x,F.affine_grid(mat,x.shape,align_corners=False),align_corners=False,padding_mode='reflection')
    y=F.grid_sample(y[:,None].float(),F.affine_grid(mat,y[:,None].shape,align_corners=False),mode='nearest',align_corners=False,padding_mode='reflection')[:,0]
    return (x*random.uniform(.85,1.12)+random.uniform(-.1,.1)).clamp(-1,1),y
@torch.no_grad()
def score(m,rows,atlas=False):
    m.eval()
    stats=np.zeros(4)
    for i in range(0,len(rows),2):
        x,y=stack(rows[i:i+2])
        with torch.autocast('cuda'):z=m(x)[:,int(atlas),::2,::2]
        t=((y==3)|(y==10)) if atlas else y==1
        q=(z>0)&(y!=42)&(y!=255)
        stats+=[int((q&t).sum()),int(q.sum()),int(t.sum()),int(t.any((1,2)).sum())]
    a,b,c,n=stats
    return dict(dice=2*a/max(1,b+c),precision=a/max(1,b),recall=a/max(1,c),positive=int(n),frames=len(rows),tp=int(a),pred=int(b),gt=int(c))
def sample(s,n):
    return [spl[s][i] for i in np.linspace(0,len(spl[s])-1,n,dtype=int)]
def main():
    torch.manual_seed(71);random.seed(71)
    m=model()
    opt=torch.optim.AdamW([dict(params=m.enc.parameters(),lr=5e-6),dict(params=m.proj.parameters(),lr=2e-5),dict(params=m.head.parameters(),lr=1e-4)])
    sc=torch.amp.GradScaler('cuda',init_scale=1024)
    pool=ThreadPoolExecutor(5)
    val=list(pool.map(load,sample('val',64)))
    print('V2 val',score(m,val),flush=True)
    pos=choose('train','ZQmRKPkyB3Q',96)
    neg=choose('train','EjKZ3ddx8eY',96)
    data=list(pool.map(load,pos+neg))
    for ep in range(1,4):
        m.train()
        for layer in m.modules():
            if isinstance(layer,nn.BatchNorm2d):layer.eval()
        order=list(range(96));random.shuffle(order)
        v=list(pool.map(load,random.sample(spl['train'],192)))
        losses=[]
        for i,j in enumerate(order):
            opt.zero_grad(set_to_none=True)
            for kind,b in enumerate([v[i*2:i*2+2],[data[j],data[96+j]]]):
                x,y=augment(*stack(b))
                with torch.autocast('cuda'):z=m(x)[:,kind,::2,::2].float()
                t=((y==3)|(y==10)) if kind else y==1
                l=loss(z,t,(y!=42)&(y!=255))
                if not torch.isfinite(l):raise ArithmeticError()
                sc.scale(l/2).backward()
                losses.append(l.item())
            sc.unscale_(opt);nn.utils.clip_grad_norm_(m.parameters(),1.)
            sc.step(opt);sc.update()
            if i%32==31:print(time.strftime('%T'),ep,i+1,np.mean(losses),flush=True)
        print('val vein',score(m,val),'training artery',score(m,data[:32],True),flush=True)
        torch.save(m.state_dict(),dest/f'e{ep}.pt')
    test=list(pool.map(load,sample('test',160)))
    out={'V2_vip':score(model(),test),'joint_vip':score(m,test)}
    for vid in ('rclg8c8dQ1Q','EKQDBj7u0-c','s8k98gGeFf0'):
        out[vid]=score(m,list(pool.map(load,choose('test',vid,80))),True)
    print(out)
    (dest/'metrics.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
