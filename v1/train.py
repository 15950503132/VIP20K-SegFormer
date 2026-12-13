import cv2,numpy as np,random,json,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from model import *
os.chdir(Path(__file__).parent)
root=Path(os.environ['VIP20K_ROOT']).resolve()
cv2.setNumThreads(1)
torch.manual_seed(42)
data=json.load(open('split.json'))
def read(pair):
 a,b=pair
 def load(n,f):return cv2.imdecode(np.fromfile(str(root/n),np.uint8),f)
 x=load(a,1); y=load(b,0)
 assert x.shape[:2]==y.shape,(a,b)
 return cv2.resize(x,(320,192),interpolation=cv2.INTER_AREA),cv2.resize(y,(320,192),interpolation=cv2.INTER_NEAREST)>0,int(y.max())
net=SegFormer().cuda()
opt=torch.optim.AdamW(net.parameters(),lr=.0003)
best=-1;start=0
if Path('last.pt').exists():
 ck=torch.load('last.pt',map_location='cpu')
 net.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);best=ck['best'];start=ck['epoch']+1
pool=ThreadPoolExecutor(4)
print(torch.cuda.get_device_name(),start)
def run(rows,train):
 net.train(train)
 scores=np.zeros(3);losses=[];mx=set()
 for i in range(0,len(rows),6):
  xs,ys,vs=zip(*pool.map(read,rows[i:i+6]));mx.update(vs)
  x=torch.from_numpy(np.stack(xs)).cuda().permute(0,3,1,2).float()/127.5-1
  y=torch.from_numpy(np.stack(ys)).cuda().float()[:,None]
  if train and random.random()<.5:x,y=x.flip(3),y.flip(3)
  with torch.set_grad_enabled(train):
   z=net(x);p=z.sigmoid()
   loss=F.binary_cross_entropy_with_logits(z,y)+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
   if train:
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
   losses.append(loss.item())
   q=z>0
   scores+=torch.stack([(q*y).sum(),q.sum(),y.sum()]).detach().cpu().numpy()
  if i%300==0:print('train' if train else 'val',i,len(rows),losses[-1],mx)
 return np.mean(losses),2*scores[0]/max(1,scores[1]+scores[2])
for epoch in range(start,11):
 random.seed(42+epoch)
 rows=random.sample(data['train'],len(data['train']))
 val=random.Random(10).sample(data['val'],len(data['val']))
 if epoch==0:rows,val=rows[:96],val[:48]
 print('epoch',epoch,time.ctime())
 tr=run(rows,True);va=run(val,False)
 print('RESULT',epoch,tr,va,time.ctime())
 def save(obj,path):
  torch.save(obj,path+'.tmp');os.replace(path+'.tmp',path)
 if epoch==0:save(net.state_dict(),'pilot.pt')
 elif va[1]>best:
  best=va[1];save(net.state_dict(),'best.pt')
 save(dict(model=net.state_dict(),opt=opt.state_dict(),best=best,epoch=epoch),'last.pt')
