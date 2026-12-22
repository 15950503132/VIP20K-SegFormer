"""Make a prediction-only preview without any source frames."""
import cv2, zipfile, numpy as np, subprocess
from pathlib import Path
for path,fps in [(Path('.'),'10000/1001'),(Path('run_20261221_225508'),'12')]:
    with zipfile.ZipFile(path/'layers.zip') as z:
        files=sorted(k[6:] for k in z.namelist() if k.startswith('tumor/'))
        proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x356','-r',fps,'-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(path/'prediction_only.mp4')],stdin=subprocess.PIPE)
        for file in files:
            def layer(name):
                return cv2.imdecode(np.frombuffer(z.read(name+'/'+file),np.uint8),0)
            tumor=layer('tumor')
            vessels=layer('vessels')
            img=np.full((356,640,3),(40,24,12),np.uint8)
            img[tumor>0]=(35,203,255)
            img[vessels==1]=(255,145,35)
            img[vessels==2]=(55,55,255)
            cv2.putText(img,'Frame '+file[:-4]+'  |  unverified predictions',(10,24),0,.5,(240,240,240),1)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        assert proc.wait()==0 and cv2.VideoCapture(str(path/'prediction_only.mp4')).get(7)==len(files)
