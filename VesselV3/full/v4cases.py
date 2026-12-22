from v4pilot import *
import base64
def encode(x,s='.png'):return base64.b64encode(cv2.imencode(s,x)[1]).decode()
def motion(frames):
 gray=[cv2.cvtColor(cv2.resize(x,(160,96)),cv2.COLOR_BGR2GRAY) for x in frames]
 fs=[]
 for p,q in zip(gray,gray[1:]):
    a=cv2.calcOpticalFlowFarneback(p,q,None,.5,3,15,3,5,1.2,0)
    fs.append(a-np.median(a.reshape(-1,2),axis=0))
 z=np.stack(fs)
 f=np.fft.rfftfreq(len(z),.1)
 spec=(abs(np.fft.rfft((z-z.mean(0))*np.hanning(len(z))[:,None,None,None],axis=0))**2).sum(-1)
 energy=spec[(f>=.8)&(f<=2.2)].sum(0)
 score=energy/(spec[1:].sum(0)+1)
 return cv2.resize((np.clip((score-.28)*1.7,0,1)*215).astype('uint8'),(640,384))
S=[]
def add(key,im,seed=None,heat=None):
 S.append(dict(id=key,x=encode(im,'.jpg'),m=encode(seed) if seed is not None else '',h=encode(heat) if heat is not None else ''))
def collect():
 for key,file,start,end,roi in [('PMC12490690','ivc/ext12490690.mp4',346,367,(88,60,972,600)),('PMC11551323','../renal/mmc1.mp4',88,115,(144,4,992,556)),('PMC6397929','../renal/icu-60-99-s001.wmv',45,74,(68,13,342,245)),('PMC10389522','ivc/ext10389522.mp4',203,240,(120,0,720,540))]:
    cap=cv2.VideoCapture(file);fps=cap.get(5);lo=round(start*fps)
    cap.set(1,lo);xx,yy,w,h=roi
    idx=[round(i*fps/10) for i in range((end-start)*10)]
    frames=[]
    for i in range(idx[-1]+1):
        ok,x=cap.read()
        if not ok:break
        if i in idx:frames.append(cv2.resize(x[yy:yy+h,xx:xx+w],(640,384),interpolation=3))
    cap.release()
    assert len(frames)==len(idx),key
    for j in np.linspace(21,len(idx)-22,12).astype(int):
        add(key+'_'+str(lo+idx[j]),frames[j],heat=motion(frames[j-20:j+21]))
    print(key,len(S),flush=True)
 for k in keys:
    folder=D/('seed_masks' if k in keys[:4] else 'cava_unspecified')/k
    seeds=sorted(folder.glob('*.png'))
    byname={p.name:p for p in paths(k)}
    for i in np.linspace(0,len(seeds)-1,8).astype(int):
        p=seeds[i];x,y=read(byname[p.name])
        m=cv2.imread(str(p),0);m[m==255]=0
        add(k+'_'+p.stem,x,m)
@torch.no_grad()
def suggest():
 m=model().eval()
 a=SegFormer();a.load_state_dict(torch.load(v2/'best.pt',map_location='cpu',weights_only=True));a.cuda().eval()
 for j in range(0,len(S),8):
    batch=S[j:j+8]
    x=np.stack([cv2.imdecode(np.frombuffer(base64.b64decode(r['x']),np.uint8),1) for r in batch])
    t=torch.from_numpy(x).cuda().permute(0,3,1,2).float()/127.5-1
    with torch.autocast('cuda'):
        z=m(t).float().softmax(1);v=a(t)[:,0].float().sigmoid()
    for r,y,u in zip(batch,z.cpu().numpy(),v.cpu().numpy()):
        cand=np.zeros_like(u,np.uint8)
        cand[u>.5]=6;cand[y[1]>.5]=6;cand[y[2]>.5]=5;cand[(y[2]>.5)&(u>.5)]=7
        r['c']=encode(cand)
if __name__=='__main__':
 collect();suggest();(D/'cases.json').write_text(json.dumps(S));print(len(S))
 (D/'review.html').write_text((D/'template.html').read_text(encoding='utf8').replace('DATA_HERE',(D/'cases.json').read_text()),encoding='utf8')
