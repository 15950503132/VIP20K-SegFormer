from pathlib import Path
import cv2,numpy as np,torch,os,sys,csv,json,subprocess,zipfile
from PIL import Image,ImageDraw,ImageFont
from torch import nn
import torch.nn.functional as F
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from v2 import SegFormer
torch.set_num_threads(3);cv2.setNumThreads(1)
device='cuda'
class Joint(nn.Module):
 def __init__(self):
    super().__init__()
    self.v=SegFormer()
    self.v.head[-1]=nn.Conv2d(64,3,1)
    self.v.load_state_dict(torch.load(D.parent/'best.pt',weights_only=True,map_location='cpu'))
    self.v.eval().requires_grad_(False)
    self.t=nn.Sequential(nn.Conv2d(256,48,1),nn.BatchNorm2d(48),nn.GELU(),nn.Dropout2d(.12),nn.Conv2d(48,24,3,padding=1),nn.GELU(),nn.Conv2d(24,1,1))
 @torch.no_grad()
 def features(self,x):
    out=[]
    for e,p in zip(self.v.enc,self.v.proj):
        x=e(x)
        out.append(F.interpolate(p(x),size=(96,160),mode='bilinear',align_corners=False))
    return torch.cat(out,1)
 @torch.no_grad()
 def forward(self,x):
    z=self.features(x)
    up=lambda a:F.interpolate(a,(384,640),mode='bilinear',align_corners=False)
    return up(self.v.head(z)).argmax(1),up(self.t(z)).sigmoid()[:,0]
def batch(xs):
 return torch.from_numpy(np.stack([cv2.resize(x,(640,384),interpolation=3) for x in xs])).to(device).permute(0,3,1,2).float()/127.5-1
def load():
 m=Joint();m.t.load_state_dict(torch.load(D/'tumor_head.pt',map_location='cpu',weights_only=True));return m.to(device).eval()
def frame(i):return cv2.imread(str(D/f'frames/{i:05}.jpg'))
def seed(i):return cv2.imread(str(D/f'tracks/{i:05}.png'),0)
def fit():
 torch.manual_seed(321);rng=np.random.default_rng(321)
 m=Joint().to(device);m.t.train()
 ids=[i for i in range(240) if (i<=55 or 80<=i<=118 or 149<=i<=171 or i>=188) and .05<seed(i).mean()<.43]
 xs=[frame(i) for i in ids];ys=[seed(i) for i in ids]
 # Earlier hilar dissection, assumed negative examples only for the pilot.
 c=cv2.VideoCapture(str(D.parent.parent/'renal/mmc1.mp4'))
 c.set(1,round(88*c.get(5)))
 for j in range(750):
    ok,x=c.read();assert ok
    if j%15==0:
        xs.append(x[4:556,144:1136]);ys.append(np.zeros_like(ys[0]))
 c.release()
 features=torch.cat([m.features(batch(xs[i:i+8])).cpu().half() for i in range(0,len(xs),8)])
 labels=torch.from_numpy(np.stack([cv2.resize(y,(160,96),interpolation=0) for y in ys])).float()
 opt=torch.optim.AdamW(m.t.parameters(),lr=.001)
 for epoch in range(12):
    for ix in np.array_split(rng.permutation(len(xs)),30):
        x=features[ix].to(device).float(); y=labels[ix].to(device)
        if rng.random()<.5:x=x.flip(3);y=y.flip(2)
        z=m.t(x)[:,0];p=z.sigmoid()
        loss=F.binary_cross_entropy_with_logits(z,y,weight=1+1.5*y)+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
        opt.zero_grad();loss.backward();opt.step()
    print(epoch+1,round(loss.item(),4),flush=True)
 torch.save(m.t.state_dict(),D/'tumor_head.pt')
 (D/'training_frames.json').write_text(json.dumps(ids))
 print(len(ids),'pseudo-positive, 50 assumed negative')
if __name__=='__main__':fit()
