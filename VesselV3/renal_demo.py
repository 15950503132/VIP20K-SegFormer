from joint import *
from PIL import ImageDraw,ImageFont
import subprocess,csv
out=base/'renal'
v2=model().eval()
v3=model().eval()
v3.load_state_dict(torch.load(base/'multi/epoch3.pt',map_location='cpu',weights_only=True))
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
def header(title,src,atlas):
    h=Image.new('RGB',(1536,444),'#0f1b2a')
    d=ImageDraw.Draw(h)
    d.text((14,10),title,font=font(24),fill='white')
    for x,s,col in [(950,'静脉','#5ebaff'),(1080,'动脉','#ff6868'),(1210,'双通道重叠','#da90ff'),(1410,'肾脏' if atlas else '无标注','#57dfae' if atlas else '#a6b6cc')]:
        d.text((x,13),s,font=font(20),fill=col)
    for i,s in enumerate(['原始画面','ATLAS 参考标注' if atlas else 'V2  静脉预测','V3  动静脉预测']):
        d.text((i*512+15,55),s,font=font(20),fill='#d0dfef')
    d.text((15,403),src,font=font(17),fill='#a6b6cc')
    d.text((1020,402),'阈值 0.50    /    仅供研究，颜色表示模型输出',font=font(18),fill='#cfdced')
    return np.asarray(h)[:,:,::-1].copy()
def paint(a,y):
    b=a.copy()
    for j,c in enumerate([(245,153,24),(44,51,251),(246,62,188),(127,225,37)],1):
        mask=(y==j).astype('uint8')
        if not mask.any():continue
        b[mask>0]=b[mask>0]*.40+np.array(c)*.60
        cv2.drawContours(b,cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,c,1)
    return b
def render(name,title,src,fps,frames,atlas=False):
    h=header(title,src,atlas)
    proc=subprocess.Popen([str(root.parent/'deps/ffmpeg.exe'),'-y','-v','error','-f','rawvideo','-pixel_format','bgr24','-video_size','1536x444','-framerate',str(fps),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(out/(name+'.mp4'))],stdin=subprocess.PIPE)
    stats=[];batch=[]
    def process():
        x=torch.from_numpy(np.stack([cv2.resize(a,(640,384),interpolation=cv2.INTER_AREA) for t,a,y in batch])).cuda().permute(0,3,1,2).float()/127.5-1
        with torch.inference_mode(),torch.autocast('cuda'):
            b=v3(x)[:,:,::2,::2]>0
            o=None if atlas else (v2(x)[:,0,::2,::2]>0).byte().cpu().numpy()
            labs=(b[:,0].byte()+2*b[:,1].byte()).cpu().numpy()
        for j,(t,a,y) in enumerate(batch):
            lab=labs[j];row=h.copy()
            w=min(508,round(304*a.shape[1]/a.shape[0]));hh=min(304,round(w*a.shape[0]/a.shape[1]))
            shape=(w,hh)
            img=cv2.resize(a,shape,interpolation=cv2.INTER_AREA)
            ref=o[j] if y is None else y
            for k,layer in enumerate([None,ref,lab]):
                pic=img if layer is None else paint(img,cv2.resize(layer,shape,interpolation=0))
                left=k*512+(512-w)//2;top=89+(304-hh)//2
                row[top:top+hh,left:left+w]=pic
            cv2.putText(row,('%02d:%05.2f'%(t//60,t%60)),(773,31),0,.62,(222,202,166),1,cv2.LINE_AA)
            proc.stdin.write(row.tobytes())
            count=len(stats)
            if count%20==0:cv2.imwrite(str(out/f'{name}_{count:03d}.jpg'),row)
            stats.append([t,int((lab&1).sum()),int((lab>>1).sum()),int((lab==3).sum()),int((ref==1).sum())])
    for f in frames:
        batch.append(f)
        if len(batch)==4:process();batch.clear()
    if batch:process()
    proc.stdin.close();assert proc.wait()==0
    with (out/(name+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['seconds','vein_px','artery_px','overlap_px','middle_vein_px']);writer.writerows(stats)
    print(name,len(stats),(np.array(stats)[:,1:]>0).sum(0),flush=True)
def clip(file,start,end,roi):
    cap=cv2.VideoCapture(str(out/file));fps=cap.get(5)
    first=round(start*fps);cap.set(1,first)
    x,y,w,h=roi
    for i in range(first,round(end*fps)):
        ok,a=cap.read()
        assert ok
        if (i-first)%2==0:yield i/fps,a[y:y+h,x:x+w],None
    cap.release()
def control():
    p=root/'train/hemicolectomy/5YDMlxTl0k8/clip_0062'
    for file in sorted((p/'masks').glob('*.png')):
        a=cv2.imread(str(p/'images'/file.with_suffix('.jpg').name))
        y=np.array(Image.open(file))
        labels=np.zeros_like(y)
        labels[y==2]=1;labels[y==3]=2;labels[y==32]=4
        yield int(file.stem.split('_')[1])/25,a,labels
render('robot','01   机器人辅助肾部分切除术','Asian Journal of Urology   /   PMC11551323   /   CC BY-NC-ND   ·   本地研究',30000/2002,clip('mmc1.mp4',88,115,(144,4,992,556)))
render('hand','02   手辅助腹腔镜肾部分切除术','Investigative and Clinical Urology   /   PMC6397929   /   CC BY-NC   ·   本地研究',12,clip('icu-60-99-s001.wmv',45,74,(68,13,342,245)))
render('atlas','03   半结肠切除术   /   可见肾脏的对照片段','ATLAS-120K   /   5YDMlxTl0k8   ·   clip 0062   /   Colorectal Disease Journal',25,control(),True)
