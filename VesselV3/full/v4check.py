from prepare import *
from collections import Counter
D=base/'vessel4'
def part(p):
 with Image.open(p) as m:y=np.array(m)
 k=10 if (y==10).any() else 11 if (y==11).any() else 0
 if not k:return
 raw=cv2.imread(str(p.parent.parent/'images'/(p.stem+'.jpg')))
 im=cv2.resize(raw,(640,384),interpolation=3)
 q=cv2.resize(y,(640,384),interpolation=0)==k
 if not q.any():return
 cv2.drawContours(im,cv2.findContours(q.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(0,255,250),2)
 cv2.putText(im,p.parents[2].name+' '+p.stem[-6:],(10,26),0,.72,(255,255,255),2)
 return cv2.resize(im,(280,168))
ims=[]
with ThreadPoolExecutor(6) as pool:
 for key in ['aTSG2tm6baY','rriqrf2Obv8','zQBHloIfhd8','SbqubK1FX50','TJNzaGq4l1I','X2n2mJxEwKs']:
    paths=sorted(atlas.glob('train/*/'+key+'/*/masks/*.png'))
    a=[z for z in pool.map(part,paths[::12]) if z is not None]
    ims.append(np.hstack([a[len(a)*j//6] for j in [1,3,5]]))
cv2.imwrite(str(D/'check.jpg'),np.vstack(ims))
