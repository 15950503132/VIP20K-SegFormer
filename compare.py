import sys,torch,json,os,cv2,numpy as np,csv,zipfile
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
os.chdir(Path(__file__).parent)
ev=Path('v1/evaluation')
r=list(csv.DictReader(open(ev/'frames.csv',encoding='utf-8-sig')))
p=np.load(ev/'pred.npy')
out=Path('results')
out.mkdir(exist_ok=True)
v=Path('v2')
root=Path(os.environ['VIP20K_ROOT'])
sys.path.insert(0,str(v))
from model import SegFormer
net=SegFormer()
net.load_state_dict(torch.load(v/'best.pt',map_location='cpu'))
net.cuda().eval()
assert json.load(open(v/'split.json'))['test']==[[a['image'],a['mask']] for a in r]
def load(i,key='image'):
 return cv2.imdecode(np.fromfile(str(root/r[i][key]),np.uint8),int(key=='image'))
def overlay(x,m,color):
 m=cv2.resize(m,(1920,1080),interpolation=0)
 y=x.copy();y[m>0]=.52*x[m>0]+.48*np.array(color)
 cv2.drawContours(y,cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,color,4)
 return y
names=['01_LDP_segment_04_cvt-3450.jpg', '02_LDP_segment_03_cvt-9850.jpg', '03_LDP_segment_05_cvt-4400.jpg', '04_LDP_segment_06_cvt-1250.jpg', '05_LDP_segment_01_cvt-4100.jpg', '06_LPD_segment_04_pic-22200.jpg', '07_LPD_segment_03_pic-16050.jpg', '08_LPD_segment_05_pic-31450.jpg', '09_LPD_segment_01_pic-36900.jpg', '10_LPD_segment_02_pic-11850.jpg']
font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',52)
with torch.no_grad(),zipfile.ZipFile(out/'VIP20K_four.zip','w') as z, open(out/'Dice_10.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['编号','原图','V1 Dice','V2 Dice','变化'])
 for j,name in enumerate(names):
  num,g,_,seg,im=name.split('_',4)
  i,=[k for k,a in enumerate(r) if a['case'].startswith(g) and a['image'].endswith('segment_'+seg+'/Image/'+im)]
  x=load(i)[:,:,::-1].copy();gt=load(i,'mask')
  m=np.unpackbits(p[i]).reshape(192,320)
  batch=np.stack([cv2.resize(load(k),(640,384),interpolation=cv2.INTER_AREA) for k in (i//2*2,i//2*2+1)])
  t=torch.from_numpy(batch).cuda().permute(0,3,1,2).float()/127.5-1
  with torch.cuda.amp.autocast():pred=net(t)
  b=(pred[i%2,0]>0).byte().cpu().numpy()
  truth=cv2.resize(gt,(320,192),interpolation=0)
  def dice(y):return 2.*(truth&y).sum()/(truth.sum()+y.sum())
  d1,d2=dice(m),dice(b[::2,::2])
  assert abs(d1-float(r[i]['Dice']))<1e-7
  print(num,round(d1,4),round(d2,4),flush=True)
  w.writerow([num,r[i]['image'],d1,d2,d2-d1])
  row=Image.new('RGB',(7760,1230),'#101c29')
  draw=ImageDraw.Draw(row)
  gold=(255,208,63);mint=(47,255,194)
  for k,(a,label,c) in enumerate([(x,f'{num}   {g}    原始图像    /    {Path(im).stem}','white'),(overlay(x,gt,gold),'专家标注',gold),(overlay(x,m,mint),f'V1.0     Dice  {d1:.3f}',mint),(overlay(x,b,mint),f'V2.0     Dice  {d2:.3f}       ({d2-d1:+.3f})',mint)]):
   left=16+1936*k
   draw.text((left+15,22),label,font=font,fill=c)
   row.paste(Image.fromarray(a),(left,116))
  row.save(out/'one.jpg',quality=94);z.write(out/'one.jpg',name)
  if j%5==0:sheet=Image.new('RGB',(3880,3075))
  sheet.paste(row.resize((3880,615),Image.Resampling.LANCZOS),(0,j%5*615))
  if j%5==4:
   sheet.save(out/(g+'_four.jpg'),quality=95)
   sheet.thumbnail((680,555));sheet.save(out/(g+'4.jpg'))
