from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os,sys,time,json,random,msvcrt,traceback
import cv2,numpy as np,torch
from torch.nn import functional as F
from model import SegFormer
os.chdir(Path(__file__).parent)
lock=open('run.lock','a+b')
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
root=Path(os.environ['VIP20K_ROOT']).resolve()
data=json.load(open('split.json'))
cases=[set('/'.join(a.split('/')[:4]) for a,b in data[k]) for k in ['train','val','test']]
assert [len(c) for c in cases]==[18,3,2] and len(set.union(*cases))==23
def log(*args):
 s=time.strftime('%F %T')+' '+ ' '.join(map(str,args))
 print(s,flush=True)
 with open('train.log','a',encoding='utf8') as f:print(s,file=f)
def save(obj,path):
 torch.save(obj,path+'.tmp');os.replace(path+'.tmp',path)
cv2.setNumThreads(1)
pool=ThreadPoolExecutor(4)
def read(pair,train):
 a,b=pair
 def load(n,flag):return cv2.imdecode(np.fromfile(str(root/n),np.uint8),flag)
 x=load(a,1);y=load(b,0)
 assert x.shape[:2]==y.shape and y.max()<=1,(a,b)
 return cv2.resize(x,(640,384),interpolation=cv2.INTER_AREA),cv2.resize(y,(640,384) if train else (320,192),interpolation=0)
def batches(rows,train):
 q=deque()
 for i in range(0,len(rows),2):
  q.append([pool.submit(read,p,train) for p in rows[i:i+2]])
  if len(q)>=10:yield [f.result() for f in q.popleft()]
 while q:yield [f.result() for f in q.popleft()]
net=SegFormer()
net.load_state_dict(torch.load('../v1/best.pt',map_location='cpu'),strict=True)
net.cuda()
opt=torch.optim.AdamW(net.parameters(),lr=3e-5)
sc=torch.cuda.amp.GradScaler(init_scale=1024)
def run(rows,mode):
 train=mode=='train';net.train(train)
 count=0;losses=[];stats=[]
 opt.zero_grad(set_to_none=True)
 for i,batch in enumerate(batches(rows,train)):
  xs,ys=zip(*batch)
  x=torch.from_numpy(np.stack(xs)).cuda().permute(0,3,1,2).float()/127.5-1
  y=torch.from_numpy(np.stack(ys)).cuda().float()[:,None]
  count+=len(batch)
  if train:
   if random.random()<.5:x,y=x.flip(3),y.flip(3)
   if random.random()<.7:
    x=(x*random.uniform(.88,1.12)+random.uniform(-.1,.1)+(torch.rand(len(batch),3,1,1,device='cuda')-.5)*.08).clamp(-1,1)
  with torch.set_grad_enabled(train):
   with torch.cuda.amp.autocast():z=net(x)
   z=z.float()
   if not train:z=z[:,:,::2,::2]
   p=z.sigmoid()
   loss=F.binary_cross_entropy_with_logits(z,y)+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
   val=loss.item()
   if not np.isfinite(val):raise ArithmeticError('nonfinite loss')
   losses.append(val)
   if train:
    group=min(6,len(rows)-(i//3)*6)
    sc.scale(loss*len(batch)/group).backward()
    if (i+1)%3==0 or count==len(rows):
     sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
     sc.step(opt);sc.update();opt.zero_grad(set_to_none=True)
   with torch.no_grad():
    q=z>0
    stats.append(torch.stack([(q*y).sum((1,2,3)),q.sum((1,2,3)),y.sum((1,2,3))],1).cpu().numpy())
  if count in (6,60) or count%300==0 or count==len(rows):
   log(mode,count,len(rows),'loss',round(np.mean(losses[-150:]),5),'peak_MB',int(torch.cuda.max_memory_allocated()/2**20),'scale',sc.get_scale())
 a=np.vstack(stats).astype(float)
 t,b,c=a.T
 dice=2*t/np.maximum(1,b+c)
 small=(c>0)&(c<.01*y.numel()/len(y))
 return dict(loss=float(np.mean(losses)),global_dice=2*t.sum()/max(1,b.sum()+c.sum()),frame_dice=dice.mean(),small_count=int(small.sum()),small_dice=dice[small].mean() if small.any() else None,precision=t.sum()/max(b.sum(),1),recall=t.sum()/max(c.sum(),1))
def main():
 log('V2',torch.cuda.get_device_name(),os.getpid(),'640x384','V1 loaded',list(map(len,cases)))
 if '--check' in sys.argv:
  random.seed(15);torch.manual_seed(15)
  before=net.head[-1].weight.detach().clone()
  log(run(random.sample(data['train'],24),'train'))
  assert not torch.equal(before,net.head[-1].weight)
  log(run(random.sample(data['val'],12),'val'))
  log('CHECK PASS');return
 start=1;best=-1;wait=0
 if Path('last.pt').exists():
  ck=torch.load('last.pt',map_location='cpu')
  net.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);sc.load_state_dict(ck['scale'])
  start=ck['epoch']+1;best=ck['best'];wait=ck['wait']
 for epoch in range(start,21):
  if wait>=4:break
  random.seed(42+epoch);torch.manual_seed(42+epoch)
  log('EPOCH',epoch)
  tr=run(random.sample(data['train'],len(data['train'])),'train')
  va=run(data['val'],'val')
  log('RESULT',epoch,'train',tr,'validation',va)
  if va['global_dice']>best:
   best=va['global_dice'];wait=0;save(net.state_dict(),'best.pt');log('BEST',epoch,best)
  else:wait+=1
  save(dict(model=net.state_dict(),opt=opt.state_dict(),scale=sc.state_dict(),epoch=epoch,best=best,wait=wait),'last.pt')
 net.load_state_dict(torch.load('best.pt',map_location='cpu'))
 result=run(data['test'],'test');log('TEST',result)
 Path('test.json').write_text(json.dumps(result,indent=2))
 log('DONE')
try:main()
except Exception:
 log(traceback.format_exc());raise
