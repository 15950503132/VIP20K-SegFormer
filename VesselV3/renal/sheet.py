import cv2,sys,numpy as np
v=cv2.VideoCapture(sys.argv[1])
fps=v.get(5);t=v.get(7)/fps
print(fps,t,v.get(3),v.get(4))
shots=[]
for sec in np.linspace(1,t-4,30):
 v.set(0,sec*1000)
 ok,a=v.read()
 if not ok:a=np.zeros((100,180,3),np.uint8)
 a=cv2.resize(a,(180,100));cv2.putText(a,str(int(sec)),(4,18),0,.55,(0,255,255),2)
 shots.append(a)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(shots[i:i+5]) for i in range(0,30,5)]))
