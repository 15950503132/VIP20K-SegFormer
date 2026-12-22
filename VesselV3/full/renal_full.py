from train import *
import subprocess,zipfile
from PIL import ImageFont,ImageDraw
out=base/'nephrectomy'
net=build();net.load_state_dict(torch.load('best.pt',map_location='cpu',weights_only=True));net.eval()
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
@torch.inference_mode()
def render(key,src,start,end,roi,h,label):
 c=cv2.VideoCapture('../renal/'+src);fps=c.get(5);lo=round(start*fps);hi=round(end*fps)
 if end==0:hi=100000
 a,b,w,v=roi
 head=Image.new('RGB',(1280,50),'#111e2d');d=ImageDraw.Draw(head)
 for x,s,color in [(14,'原图   /   '+label,'white'),(655,'V3.1   /   血管预测','white'),(956,'● 静脉','#36baff'),(1060,'● 动脉','#ff574f'),(1158,'研究用','#97acc1')]:
    d.text((x,10),s,fill=color,font=font(20))
 top=np.array(head)[:,:,::-1].copy()
 cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'1280x{h+90}','-r',str(fps),'-i','-','-an','-vcodec','libx264','-threads','4','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(key+'.mp4'))]
 pr=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 for _ in range(lo):assert c.grab()
 n=0
 with zipfile.ZipFile(out/(key+'_labels.zip'),'w') as archive,open(out/(key+'.csv'),'w',newline='') as file:
    wr=csv.writer(file);wr.writerow(['source_frame','source_seconds','vein_pixels','artery_pixels','width','height'])
    for i in range(lo,hi,12):
        batch=[]
        for j in range(i,min(i+12,hi)):
            ok,x=c.read()
            if not ok:break
            batch.append(x[b:b+v,a:a+w])
        if not batch:break
        inp=torch.from_numpy(np.stack([cv2.resize(x,(640,384),interpolation=3) for x in batch])).cuda().permute(0,3,1,2).float()/127.5-1
        with torch.autocast('cuda'): ls=net(inp).argmax(1).byte().cpu().numpy()
        for j,(x,y) in enumerate(zip(batch,ls),i):
            mask=cv2.resize(y,(w,v),interpolation=0)
            archive.writestr(f'{j:06}.png',cv2.imencode('.png',mask,[16,3])[1].tobytes())
            counts=np.bincount(mask.ravel(),minlength=3);wr.writerow([j,round(j/fps,4),*counts[1:],w,v])
            left=cv2.resize(x,(640,h),interpolation=3);right=left.copy();q=cv2.resize(y,(640,h),interpolation=0)
            for k,col in [(1,(255,159,12)),(2,(36,55,255))]:
                m=cv2.compare(q,k,cv2.CMP_EQ)
                if not cv2.countNonZero(m):continue
                layer=np.full_like(right,col);cv2.copyTo(cv2.addWeighted(right,.48,layer,.52,0),m,right)
                cv2.drawContours(right,cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,col,1)
            foot=np.full((40,1280,3),(45,30,17),np.uint8)
            cv2.putText(foot,f'{key}   |   source {j/fps:06.2f} s    frame {j}                    vein {counts[1]/mask.size:.2%}      artery {counts[2]/mask.size:.2%}',(14,27),0,.63,(223,211,192),1,cv2.LINE_AA)
            panel=np.vstack([top,np.hstack([left,right]),foot])
            pr.stdin.write(panel.tobytes());n+=1
            if any(j==round(s*fps) for s in ([36,43,49,55,64,72,80] if end==0 else [82,92,99,104,109,112,116,137,230])):cv2.imwrite(str(out/(key+str(round(j/fps))+'.jpg')),panel)
        if n%1200==0:print(key,n,flush=True)
 c.release();pr.stdin.close();assert pr.wait()==0;print('done',key,n,flush=True)
render('PMC6397929','icu-60-99-s001.wmv',10,0,(70,10,338,246),466,'手辅助腹腔镜肾部分切除术')
render('PMC11551323','mmc1.mp4',60,367,(144,4,992,552),356,'机器人辅助肾部分切除术')
