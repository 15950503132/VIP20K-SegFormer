import os,json
from pathlib import Path
root=Path(os.environ['VIP20K_ROOT']).resolve()
base=Path(__file__).resolve().parent
files={f.relative_to(root).as_posix() for f in (root/'VIP20K'/'VIP20K').rglob('*') if f.suffix.lower() in ('.jpg','.png')}
data=dict(train=[],val=[],test=[])
missing=[]
for n in sorted(files):
 if '/Image/' not in n or not n.endswith('.jpg'):continue
 m=n.replace('/Image/','/Mask/')[:-4]+'_mask.png'
 if m not in files:missing.append(n);continue
 g,c=n.split('/')[2:4]
 i=int(c.split()[-1])
 split='test' if i==1 else 'val' if i==2 or (g.startswith('LDP') and i==3) else 'train'
 data[split].append([n,m])
for k,v in data.items():print(k,len(v),len(set(a.split('/segment')[0] for a,b in v)))
assert [len(data[k]) for k in ('train','val','test')]==[14542,2384,1946], 'Check VIP20K_ROOT or dataset version'
for sub in ['v1','v2']:
 (base/sub/'split.json').write_text(json.dumps(data))
