from v4pilot import *
from ivc_test import draw,panel
@torch.no_grad()
def run():
 f=np.memmap(D/'ao.cache',mode='r',shape=(3343,384,640,4),dtype='uint8')
 m=model().eval();n=model().eval();n.load_state_dict(torch.load(D/'aorta_only.pt',map_location='cpu',weights_only=True))
 pos=np.where(np.array([f[i,:,:,3].any() for i in range(1710,3343)]))[0]+1710
 picks=set(pos[np.linspace(0,len(pos)-1,5).astype(int)])
 views=[];stats=[]
 for i in range(1710,3343,8):
    x,y=tensors(torch.from_numpy(f[list(range(i,min(3343,i+8)))]),False)
    with torch.autocast('cuda'):z=n(x)
    q=z.float().softmax(1)[:,2]
    if any(j in picks for j in range(i,i+len(x))):
        with torch.autocast('cuda'):old=m(x).float().softmax(1)[:,2]
        for j in range(i,i+len(x)):
            if j not in picks:continue
            im=f[j,:,:,:3]
            views.append(panel([im,draw(im,f[j,:,:,3]>0,[30,220,80]),draw(im,(old[j-i]>.5).cpu().numpy()),draw(im,(q[j-i]>.5).cpu().numpy())],['Held-out video','ATLAS aorta','V3.1 artery > 0.5','Aorta pilot > 0.5']))
    out=[]
    for t in [.5,.7,.8,.9,.95]:
        a=q>t
        out.append(torch.stack([(a*y).sum((1,2)),a.sum((1,2)),y.sum((1,2))],1))
    stats.append(torch.stack(out,1).cpu().numpy())
 data=np.concatenate(stats)
 for j,t in enumerate([.5,.7,.8,.9,.95]):
    a=data[:,j].astype(float);tp,p,g=a.sum(0)
    print(t,round(2*tp/(p+g),4),round(tp/max(1,p),4),round(tp/g,4),int(((a[:,2]==0)&(a[:,1]>=1229)).sum()))
 cv2.imwrite(str(D/'validation.jpg'),cv2.resize(np.vstack(views),(1120,966)))
run()
