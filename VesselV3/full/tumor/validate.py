from pathlib import Path
import csv,zipfile,cv2,numpy as np
for d in (Path('.'),Path('run_20261221_225508')):
 c=cv2.VideoCapture(str(d/'joint.mp4'));rows=list(csv.DictReader(open(d/'predictions.csv')));n=len(rows)
 assert n==int(c.get(7))
 for i in [0,n//2,n-1]:
    c.set(1,i);assert c.read()[0]
 z=zipfile.ZipFile(d/'layers.zip');assert z.testzip() is None
 a=np.array([int(x['tumor_px']) for x in rows])
 print(d,n,c.get(5),len(z.namelist()),sum(a>0),sum(a>640*356*.01),a.max(),rows[-1])
