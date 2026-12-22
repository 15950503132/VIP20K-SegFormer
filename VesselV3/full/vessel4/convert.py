from pathlib import Path
from PIL import Image
import numpy as np,json,sys,base64,io
D=Path(__file__).resolve().parent
def convert(src,dest):
 rows={r['id']:r for r in json.loads((D/'cases.json').read_text())}
 dest.mkdir(exist_ok=True)
 for r in json.loads(src.read_text(encoding='utf-8-sig')):
    if r['confirmed'] is not True:continue
    item=rows[r['id']]
    m=np.full(640*384,255,np.uint8)
    for a,b,c in r['runs']:
        assert 0<=a<b<=len(m) and c in (1,2,3,4)
        m[a:b]=c
    if (m!=255).any():
        (dest/(r['id']+'.jpg')).write_bytes(base64.b64decode(item['x']))
        Image.fromarray(m.reshape(384,640)).save(dest/(r['id']+'.png'))
if __name__=='__main__':
 from datetime import datetime
 target=D/('confirmed_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
 convert(Path(sys.argv[1]),target)
 print(target,len(list(target.glob('*.png'))))
