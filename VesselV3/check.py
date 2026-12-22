from pilot import *
model=V3().cuda().eval()
model.load_state_dict(torch.load('pilot.pt',weights_only=True,map_location='cpu'))
rows=[]
for split,vid in [('train','ZQmRKPkyB3Q'),('test','rclg8c8dQ1Q'),('test','EKQDBj7u0-c'),('test','s8k98gGeFf0')]:
    paths=choose(split,vid,96 if split=='train' else 80)
    tp=pred=gt=0;best=-1
    for i in range(0,len(paths),2):
        x,y=batch(paths[i:i+2])
        with torch.no_grad(),torch.autocast('cuda'):o=model(x)[:,1,::2,::2]
        q=(o>0)&(y!=42)&(y!=255);t=(y==3)|(y==10)
        tp+=int((q&t).sum());pred+=int(q.sum());gt+=int(t.sum())
        for j in range(2):
            if t[j].sum()>best:
                best=int(t[j].sum());p=paths[i+j]
                im=read(p)[0]
                def draw(mask,color):
                    a=im.copy();m=cv2.resize(mask.cpu().numpy().astype('uint8'),(640,384),interpolation=0)>0
                    a[m]=a[m]*.3+np.array(color)*.7
                    return a
                row=np.hstack([im,draw(t[j],[0,240,255]),draw(q[j],[255,255,0])])
                path=p
    print(vid,2*tp/max(1,pred+gt),path.name,Image.open(path).getpalette()[9:12],flush=True)
    cv2.putText(row,split+' '+vid,(10,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
    rows.append(row)
cv2.imwrite('examples.jpg',cv2.resize(np.vstack(rows),(960,768)))
