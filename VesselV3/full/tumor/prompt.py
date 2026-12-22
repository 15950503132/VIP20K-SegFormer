from track import *
import time,subprocess
from PIL import Image,ImageTk
import tkinter as tk
from tkinter import filedialog
def choose():
 root=tk.Tk();root.title('框选待跟踪区域 · 研究原型');root.withdraw()
 path=sys.argv[1] if len(sys.argv)>1 else filedialog.askopenfilename(title='选择腔镜视频')
 if not path:raise SystemExit
 cap=cv2.VideoCapture(path);n=int(cap.get(7));assert n>0
 root.deiconify();tk.Label(root,text='拖动滑块选择起始帧，再拖框圈出候选区域。跟踪后续约 10 秒。').pack()
 canvas=tk.Canvas(root,width=640,height=356,highlightthickness=0);canvas.pack()
 region=[];answer=[]
 def show(v):
    region.clear();cap.set(1,int(float(v)));ok,x=cap.read();canvas.delete('all')
    if ok:
        canvas.im=ImageTk.PhotoImage(Image.fromarray(cv2.resize(x,(640,356))[:,:,::-1]))
        canvas.create_image(0,0,anchor='nw',image=canvas.im)
 def press(e):
    region[:]=[e.x,e.y];canvas.delete('rect')
 def drag(e):
    if not region:return
    region[2:]=[min(639,max(0,e.x)),min(355,max(0,e.y))]
    canvas.delete('rect');canvas.create_rectangle(*region,outline='yellow',width=2,tags='rect')
 def start():
    if len(region)!=4:return
    a,b,c,d=region
    if abs(a-c)<6 or abs(b-d)<6:return
    answer.extend([path,slider.get(),[min(a,c),min(b,d),max(a,c),max(b,d)]])
    root.destroy()
 canvas.bind('<Button-1>',press);canvas.bind('<B1-Motion>',drag)
 slider=tk.Scale(root,from_=0,to=n-1,length=640,orient='horizontal',command=show);slider.pack()
 tk.Button(root,text='确认选框并开始跟踪',command=start).pack();show(0);root.mainloop();cap.release()
 if not answer:raise SystemExit
 return answer
@torch.inference_mode()
def run(path,start,box,duration=10):
 d=D/time.strftime('prompt_%Y%m%d_%H%M%S');d.mkdir()
 frames=d/'frames';frames.mkdir();cap=cv2.VideoCapture(path);fps=cap.get(5);cap.set(1,start)
 step=max(1,round(fps/10));ids=[]
 for j in range(round(duration*fps)):
    ok,x=cap.read()
    if not ok:break
    if j%step==0:
        cv2.imwrite(str(frames/f'{len(ids):05}.jpg'),cv2.resize(x,(640,356)))
        ids.append(start+j)
 cap.release();assert ids
 (d/'prompt.json').write_text(json.dumps(dict(frames=ids,box=box,fps=fps)))
 p=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml','sam2.1_hiera_tiny.pt',apply_postprocessing=False)
 proc=subprocess.Popen(['ffmpeg','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1280x356','-r',str(fps/step),'-i','-','-vcodec','libx264','-threads','3','-crf','18','-pix_fmt','yuv420p',str(d/'prompt.mp4')],stdin=subprocess.PIPE)
 with torch.autocast('cuda',dtype=torch.bfloat16):
    state=p.init_state(str(frames),offload_video_to_cpu=True,offload_state_to_cpu=True)
    p.add_new_points_or_box(state,0,1,box=np.array(box))
    for i,_,logits in p.propagate_in_video(state):
        mask=(logits[0,0]>0).cpu().numpy()
        cv2.imwrite(str(d/f'{ids[i]:06}.png'),mask.astype('uint8'))
        x=cv2.imread(str(frames/f'{i:05}.jpg'));y=x.copy()
        y[mask]=y[mask]*.55+np.array([35,203,255])*.45
        cv2.putText(y,'Prompt only - unverified',(8,28),0,.7,(255,255,255),2)
        proc.stdin.write(np.hstack([x,y]).tobytes())
 proc.stdin.close();assert proc.wait()==0
 print(d);return d
if __name__=='__main__':
 if '--test' in sys.argv:run('hand.mp4',620,[285,158,521,346],3)
 else:os.startfile(str(run(*choose())))
