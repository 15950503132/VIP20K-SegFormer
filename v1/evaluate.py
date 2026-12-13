import cv2,numpy as np,json,os,csv,torch
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from model import SegFormer
os.chdir(Path(__file__).parent)
out=Path(os.environ.get('OUT','evaluation'))
out.mkdir(exist_ok=True)
root=Path(os.environ['VIP20K_ROOT']).resolve()
cv2.setNumThreads(1)
data=json.load(open('split.json'))
rows=data['test']
case=lambda a:'/'.join(a.split('/')[2:4])
assert len(rows)==len(set(a for a,b in rows))==1946
assert not {case(a) for a,b in rows}&{case(a) for a,b in data['train']+data['val']}
def read(pair):
 a,b=pair
 def load(n,f):return cv2.imdecode(np.fromfile(str(root/n),np.uint8),f)
 x=load(a,1); y=load(b,0)
 assert x.shape[:2]==y.shape and y.max()<=1,(a,b)
 return cv2.resize(x,(320,192),interpolation=cv2.INTER_AREA),cv2.resize(y,(320,192),interpolation=cv2.INTER_NEAREST)>0
net=SegFormer()
net.load_state_dict(torch.load('best.pt',map_location='cpu'))
net.cuda().eval()
masks=[]
with torch.inference_mode(),ThreadPoolExecutor(4) as pool,open(out/'frames.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['case','image','mask','TP','FP','FN','Dice'])
 for i in range(0,len(rows),6):
  batch=rows[i:i+6]
  xs,ys=zip(*pool.map(read,batch))
  x=torch.from_numpy(np.stack(xs)).cuda().permute(0,3,1,2).float()/127.5-1
  preds=(net(x)[:,0]>0).cpu().numpy()
  for (a,b),y,p in zip(batch,ys,preds):
   t=int((y&p).sum());fp=int(p.sum())-t;fn=int(y.sum())-t
   w.writerow([case(a),a,b,t,fp,fn,2*t/(2*t+fp+fn) if 2*t+fp+fn else ''])
   masks.append(np.packbits(p))
  if i%300==0:print(i,case(batch[0][0]),flush=True)
np.save(out/'pred.npy',masks)
print('done',len(masks))
