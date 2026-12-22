from pathlib import Path
import json,torch,numpy as np,cv2,random
from PIL import Image
from v2 import SegFormer
from torch import nn
from torch.nn import functional as F
base=Path(__file__).resolve().parent
root=base.parent/'ATLAS-120K'/'annotations'
checkpoint=base.parent/'v2'/'best.pt'
class V3(SegFormer):
    def __init__(self):
        super().__init__()
        self.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
        self.requires_grad_(False)
        self.artery=nn.Sequential(nn.Conv2d(256,32,1),nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,1,1))
    def features(self,x):
        size=(x.shape[-2]//4,x.shape[-1]//4)
        out=[]
        for e,p in zip(self.enc,self.proj):
            x=e(x)
            out.append(F.interpolate(p(x),size=size,mode='bilinear',align_corners=False))
        return torch.cat(out,1)
    def forward(self,x):
        z=self.features(x)
        return F.interpolate(torch.cat([self.head(z),self.artery(z)],1),size=x.shape[-2:],mode='bilinear',align_corners=False)
def read(p):
    im=cv2.imread(str(p.parent.parent/'images'/p.with_suffix('.jpg').name))
    mask=np.array(Image.open(p))
    assert mask.ndim==2 and im.shape[:2]==mask.shape
    return cv2.resize(im,(640,384),interpolation=cv2.INTER_AREA),cv2.resize(mask,(320,192),interpolation=cv2.INTER_NEAREST)
def batch(items):
    x,y=zip(*[read(p) for p in items])
    return torch.tensor(np.stack(x),device='cuda').permute(0,3,1,2).float()/127.5-1,torch.tensor(np.stack(y),device='cuda')
def choose(split,vid,n):
    paths=sorted(root.glob(split+'/*/'+vid+'/*/masks/*.png'))
    return [paths[i] for i in np.linspace(0,len(paths)-1,n,dtype=int)]
def main():
    torch.manual_seed(21);random.seed(21);cv2.setNumThreads(1)
    model=V3().cuda().eval()
    train=sum([choose('train',vid,96) for vid in ('ZQmRKPkyB3Q','EjKZ3ddx8eY')],[])
    tests={vid:choose('test',vid,80) for vid in ('rclg8c8dQ1Q','EKQDBj7u0-c','s8k98gGeFf0')}
    ref=SegFormer().cuda().eval()
    ref.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    x,_=batch(train[:1])
    with torch.no_grad():baseline=ref(x)
    cache=[]
    for i in range(0,len(train),2):
        x,y=batch(train[i:i+2])
        with torch.no_grad(),torch.autocast('cuda'):z=model.features(x)
        cache.append((z.half().cpu(),y.cpu()))
    print('cached',len(train),flush=True)
    opt=torch.optim.AdamW(model.artery.parameters(),lr=.001)
    for ep in range(3):
        random.shuffle(cache)
        losses=[]
        for z,y in cache:
            z=z.cuda().float();y=y.cuda()
            valid=(y!=42)&(y!=255)
            if not valid.any():continue
            t=((y==3)|(y==10)).float()
            logits=F.interpolate(model.artery(z),size=y.shape[-2:],mode='bilinear',align_corners=False)[:,0]
            prob=logits.sigmoid()*valid
            loss=F.binary_cross_entropy_with_logits(logits[valid],t[valid],pos_weight=torch.tensor(4.,device='cuda'))
            if t.sum()>0:loss=loss+1-(2*(prob*t).sum()+1)/(prob.sum()+t.sum()+1)
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
        print('epoch',ep+1,np.mean(losses),flush=True)
    x,_=batch(train[:1])
    with torch.no_grad():torch.testing.assert_close(model(x)[:,:1],baseline)
    torch.save(model.state_dict(),base/'pilot.pt')
    results={}
    for vid,paths in tests.items():
        tp=pred=gt=pos=0
        for i in range(0,len(paths),2):
            x,y=batch(paths[i:i+2])
            with torch.no_grad(),torch.autocast('cuda'):o=model(x)[:,1,::2,::2]
            q=(o>0)&(y!=42)&(y!=255);t=(y==3)|(y==10)
            tp+=int((q&t).sum());pred+=int(q.sum());gt+=int(t.sum());pos+=int(t.any((1,2)).sum())
        results[vid]=dict(frames=len(paths),positive=pos,tp=tp,pred=pred,gt=gt,dice=2*tp/max(1,pred+gt))
        print(vid,results[vid],flush=True)
    (base/'results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
