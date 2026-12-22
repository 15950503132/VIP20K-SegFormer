from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import csv
from concurrent.futures import ThreadPoolExecutor
target=Path('../ATLAS-120K/annotations/train/hemicolectomy/5YDMlxTl0k8')
def scan(p):
    with Image.open(p) as im:h=im.histogram()
    if h[32] and h[2]:return [p.parent.parent.name,p.stem,h[32],h[2],h[3],p]
with ThreadPoolExecutor(6) as pool:rows=[r for r in pool.map(scan,sorted(target.glob('*/masks/*.png'))) if r]
assert len(rows)==85 and sum(bool(r[4]) for r in rows)==34
with open('kidney85.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['clip','frame','kidney_pixels','vein_pixels','artery_pixels','mask']);w.writerows(rows)
im=Image.new('RGB',(960,352),'#101928');draw=ImageDraw.Draw(im)
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
for x,label,col in [(16,'ATLAS  ·  半结肠切除术参考标注', 'white'),(400,'肾脏','#47d7ad'),(519,'主要静脉','#499dff'),(666,'主要动脉','#ff6767'),(814,'其他结构','#abb6c7')]:
    draw.text((x,10),label,fill=col,font=font)
for i,r in enumerate([max(rows,key=lambda x:min(x[2:5])),max([x for x in rows if not x[4]],key=lambda x:min(x[2:4]))]):
    p=Image.open(r[-1]).resize((464,261),Image.Resampling.NEAREST)
    pal=[(16,25,40)]+[(58,70,88)]*255
    pal[32]=(71,215,173);pal[2]=(73,157,255);pal[3]=(255,103,103)
    p.putpalette(sum([list(c) for c in pal],[]))
    im.paste(p.convert('RGB'),(10+i*476,46))
    draw.text((15+i*476,315),r[0]+'   /   '+r[1],fill='white',font=font)
im.save('kidney.png')
