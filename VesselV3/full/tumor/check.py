import cv2,numpy as np
ims=[]
for i in range(0,340,17):
 x=cv2.imread(f'frames/{i:05}.jpg');q=cv2.imread(f'tracks/{i:05}.png',0)>0
 x[q]=.6*x[q]+.4*np.array([0,255,255])
 cv2.putText(x,str(i),(4,39),0,1,(255,255,255),2)
 ims.append(cv2.resize(x,(210,117)))
cv2.imwrite('check.jpg',np.vstack([np.hstack(ims[j:j+4]) for j in range(0,20,4)]))
