import cv2,subprocess,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
for key,offset,start,duration in [('PMC11551323',60,91,27),('PMC6397929',10,36,25)]:
 subprocess.run(['ffmpeg','-loglevel','error','-y','-ss',str(start-offset),'-i',key+'.mp4','-frames:v',str(24*duration),'-an','-vf','setpts=PTS-STARTPTS,fps=24,pad=1280:556:0:(oh-ih)/2:color=0x101c29','-c:v','libx264','-crf','18','-threads','4','-preset','veryfast',key+'_short.mp4'],check=True)
Path('list.txt').write_text("file 'PMC11551323_short.mp4'\nfile 'PMC6397929_short.mp4'\n")
subprocess.run(['ffmpeg','-loglevel','error','-y','-f','concat','-safe','0','-i','list.txt','-c','copy','-movflags','+faststart','review52.mp4'],check=True)
v=cv2.VideoCapture('review52.mp4')
assert int(v.get(7))==1248
for j in (0,503,735,1247):
 v.set(1,j);assert v.read()[0]
print('52s OK')
