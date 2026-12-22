from joint_tumor import *
from itertools import islice
def paint(x,q,c):
 o=x.copy();o[q]=o[q]*.54+np.array(c)*.46
 cv2.drawContours(o,cv2.findContours(q.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,c,2)
 return o
def panels(x,v,y,ref):
 a=paint(x,y,(35,203,255))
 for k,col in [(1,(255,145,35)),(2,(55,55,255))]:
    cv2.drawContours(a,cv2.findContours((v==k).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,col,2)
 ims=[x,a] if ref is None else [x,paint(x,ref,(56,223,153)),a]
 return np.hstack([cv2.resize(p,(512,284)) for p in ims])
def header(sam):
 captions=['原始术野']+(['提示跟踪草稿 · SAM 2.1'] if sam else [])+['自动候选 · 肿瘤黄 / 静脉蓝 / 动脉红']
 h=Image.new('RGB',(512*len(captions),48),'#0e2135');d=ImageDraw.Draw(h)
 for k,t in enumerate(captions):d.text((k*512+13,8),t,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21),fill='white')
 return np.array(h)[:,:,::-1]
def source(path):
 if not path:
    for i,j in enumerate(json.loads((D/'ids.json').read_text())):yield j,frame(i),seed(i)>0
 else:
    cap=cv2.VideoCapture(path)
    if not cap.isOpened():raise FileNotFoundError(path)
    step=max(1,round(cap.get(5)/10));j=0
    while True:
        ok,x=cap.read()
        if not ok:break
        if j%step==0:yield j,cv2.resize(x,(640,356)),None
        j+=1
    cap.release()
def run(path=None):
 m=load();it=source(path);head=header(path is None);w=head.shape[1]
 out=D if not path else D/('run_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(exist_ok=True)
 fps=30000/1001
 if path:
    c=cv2.VideoCapture(path);fps=c.get(5);c.release()
 rate=fps/max(1,round(fps/10))
 proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x366','-r',str(rate),'-i','-','-vcodec','libx264','-threads','3','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'joint.mp4')],stdin=subprocess.PIPE)
 views=[];idx=0
 with zipfile.ZipFile(out/'layers.zip','w') as z,open(out/'predictions.csv','w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['source_frame','seconds','tumor_px','vein_px','artery_px','prompt_px'])
    while True:
        items=list(islice(it,8))
        if not items:break
        x=batch([r[1] for r in items]);v,t=m(x)
        if idx==0:
            assert torch.equal(v,m.v(x).argmax(1))
        for (j,im,ref),q,p in zip(items,v.byte().cpu().numpy(),t.cpu().numpy()):
            q=cv2.resize(q,(640,356),interpolation=0);y=cv2.resize(p,(640,356))>.5
            for name,layer in [('vessels',q),('tumor',y),('prompt',ref)]:
                if layer is not None:z.writestr(f'{name}/{j:06}.png',cv2.imencode('.png',layer.astype('uint8'))[1].tobytes())
            wr.writerow([j,round(j/fps,3),int(y.sum()),int((q==1).sum()),int((q==2).sum()),int(ref.sum()) if ref is not None else ''])
            foot=np.full((34,w,3),(53,33,14),np.uint8)
            cv2.putText(foot,f'Source {j/fps:.2f} s    |    frame {j}    |    Research prototype - unverified candidates only',(15,23),0,.56,(245,225,200),1,cv2.LINE_AA)
            image=np.vstack([head,panels(im,q,y,ref),foot]);proc.stdin.write(image.tobytes())
            if idx in (20,68,100,202,310):views.append(image)
            idx+=1
 proc.stdin.close();assert proc.wait()==0
 if views:cv2.imwrite(str(out/'preview.jpg'),cv2.resize(np.vstack(views),(w*2//3,len(views)*244)))
 print(out,idx)
if __name__=='__main__':
 import time
 run(sys.argv[1] if len(sys.argv)>1 else None)
