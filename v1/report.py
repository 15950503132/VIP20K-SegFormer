import cv2,numpy as np,os,csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
os.chdir(Path(__file__).parent)
out=Path(os.environ.get('OUT','evaluation'))
root=Path(os.environ['VIP20K_ROOT']).resolve()
rows=list(csv.DictReader(open(out/'frames.csv',encoding='utf-8-sig')))
pred=np.load(out/'pred.npy')
assert len(rows)==len(pred)==1946
img=Image.new('RGB',(1500,2180),'#101d2e')
d=ImageDraw.Draw(img)
def label(x,y,s,size=24,c='#eaf3ff'):
 d.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c)
label(30,18,'VIP20K    /    独立测试集 · 静脉分割',38)
label(30,84,'原始腔镜图像',26)
label(515,84,'专家标注',26,'#46edbe')
label(1000,84,'模型预测',26,'#ffb347')
def overlay(x,m,color):
 y=x.copy()
 y[m]=.5*y[m]+.5*np.array(color)
 cv2.drawContours(y,cv2.findContours(m.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,color,2)
 return y
with open(out/'metrics.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['case','frames','TP','FP','FN','Dice','IoU','Precision','Recall','empty_GT','empty_GT_with_prediction','positive_GT_no_prediction'])
 for j,g in enumerate(sorted({r['case'] for r in rows})+['All']):
  ids=[i for i,r in enumerate(rows) if g=='All' or r['case']==g]
  a=np.array([[int(rows[i][k]) for k in ('TP','FP','FN')] for i in ids])
  t,p,n=a.sum(0); neg=a[:,0]+a[:,2]==0
  result=[g,len(ids),t,p,n,2*t/(2*t+p+n),t/(t+p+n),t/(t+p),t/(t+n),neg.sum(),(neg&(a[:,1]>0)).sum(),((~neg)&(a[:,0]+a[:,1]==0)).sum()]
  print(result);w.writerow(result)
  if g=='All':continue
  ids=sorted([i for i in ids if int(rows[i]['TP'])+int(rows[i]['FN'])>0],key=lambda i:float(rows[i]['Dice']))
  for k,q in enumerate([.1,.5,.9]):
   i=ids[round(q*(len(ids)-1))];r=rows[i]
   def load(key,mode):return cv2.imdecode(np.fromfile(str(root/r[key]),np.uint8),mode)
   x=cv2.resize(load('image',1),(480,270),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
   y=cv2.resize(load('mask',0),(320,192),interpolation=0)
   scale=lambda m:cv2.resize(m,(480,270),interpolation=0)>0
   z=scale(np.unpackbits(pred[i]).reshape(192,320))
   top=135+(j*3+k)*328
   label(30,top,"%s    ·    P%d    ·    Dice %.3f    |    %s"%(g,int(q*100),float(r['Dice']),r['image'].split('/Case 01/')[-1]),22)
   for h,v in enumerate([x,overlay(x,scale(y),(44,244,187)),overlay(x,z,(255,167,43))]):
    img.paste(Image.fromarray(v),(30+h*485,top+40))
label(30,2110,'每例按有标注帧的 Dice 从低到高排列，选取第 10、50、90 百分位附近的帧。仅供研究。',23,'#afc4df')
img.save(out/'comparison.jpg',quality=94)
img.thumbnail((490,750));img.save('preview.jpg')
