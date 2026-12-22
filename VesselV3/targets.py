import csv,collections,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
base=Path(__file__).resolve().parent
a=base.parent/'ATLAS-120K'
sys.path.insert(0,str(a/'official'))
from atlas120k_tools.classes import atlas_classes
colors={c.color:c.id for c in atlas_classes}
def scan(p):
    with Image.open(p) as im:
        if im.mode in ('P','L'):ids=set(i for i,n in enumerate(im.histogram()) if n)
        else:
            counts=im.convert('RGB').getcolors(512)
            if counts is None:return {'unknown'}
            ids={colors.get(col,-1) for n,col in counts}
    labels={c for c in ids if c in [2,3,10,11,32,40]}
    if -1 in ids:labels.add('unknown')
    if 32 in ids:
        for i in [2,3,10,11]:
            if i in ids: labels.add('K'+str(i))
        if ids&{2,3,10,11}:labels.add('Kany')
    return labels
keys=[2,3,10,11,32,40,'K2','K3','K10','K11','Kany','unknown']
with ThreadPoolExecutor(5) as pool,open(base/'priority.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['split','procedure','id','masks','images','vein','artery','aorta','cava','kidney','ureter','kidney_vein','kidney_artery','kidney_aorta','kidney_cava','kidney_vessel','unmapped','url'])
    for row in csv.DictReader(open(a/'audit.csv',encoding='utf-8-sig')):
        s,proc,v=(row[i] for i in ['split','procedure','video'])
        if int(row['kidney'])+int(row['unreadable'])==0:
            c=collections.Counter(dict(zip(keys[:6],[int(row[k]) for k in ['major vein','major artery','aorta','vena cava','kidney','ureter']])))
        else:
            c=collections.Counter()
            for labels in pool.map(scan,(a/'annotations'/s/proc/v).glob('*/masks/*.png')):c.update(labels)
            print(v,c,flush=True)
        w.writerow([s,proc,v,row['masks'],row['paired'],*[c[i] for i in keys],'https://youtu.be/'+v])
        f.flush()
