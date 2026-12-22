import cv2,glob,numpy as np
for p in glob.glob('ivc/ext*.mp4'):
 cap=cv2.VideoCapture(p);fps=cap.get(5);n=int(cap.get(7));print(p,n/fps,fps,cap.get(3),cap.get(4))
 ims=[]
 for f in np.linspace(0,n-10,24).astype(int):
    cap.set(1,f);ok,x=cap.read()
    if not ok:break
    x=cv2.resize(x,(200,112));cv2.putText(x,str(int(f/fps)),(1,20),0,.55,(0,255,255),2);ims.append(x)
 if len(ims)==24:cv2.imwrite(p[:-4]+'grid.jpg',np.vstack([np.hstack(ims[j:j+4]) for j in range(0,24,4)]))
