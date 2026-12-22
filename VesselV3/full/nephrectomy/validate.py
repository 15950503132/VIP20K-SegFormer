import csv,cv2,zipfile,numpy as np
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
summary=[]
for key in ['PMC6397929','PMC11551323']:
 rows=list(csv.DictReader(open(key+'.csv')))
 c=cv2.VideoCapture(key+'.mp4');n=int(c.get(7));fps=c.get(5)
 assert len(rows)==n
 with zipfile.ZipFile(key+'_labels.zip') as z:
    assert len(z.namelist())==n and z.testzip() is None
    for j in [0,n//2,n-1]:
        r=rows[j];p=cv2.imdecode(np.frombuffer(z.read(r['source_frame'].zfill(6)+'.png'),np.uint8),0)
        assert (p==1).sum()==int(r['vein_pixels']) and (p==2).sum()==int(r['artery_pixels'])
        c.set(1,j);assert c.read()[0]
 c.release()
 summary.append((key,n,round(n/fps,2),sum(int(r['vein_pixels'])+int(r['artery_pixels'])==0 for r in rows)))
 print(summary[-1],flush=True)
with open('summary.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['source','frames','duration_sec','empty_frames']);w.writerows(summary)
