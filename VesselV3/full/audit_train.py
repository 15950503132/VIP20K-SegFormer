import train as t
from train import *
from collections import defaultdict
rows=list(csv.DictReader(open('pairs.csv',encoding='utf-8-sig')))
t.frames=np.memmap('frames.uint8',mode='r',dtype=np.uint8,shape=(len(rows),384,640,4))
t.pool=ThreadPoolExecutor(2)
groups=defaultdict(list)
for i,r in enumerate(rows):
    if r['source']=='atlas' and r['split'] in ['train','val']:
        x,y=map(Path,(r['image'],r['mask']))
        assert x.stem==y.stem and x.parent.parent==y.parent.parent
        groups[r['case']].append(i)
for name,ids in groups.items():
    d=Path(rows[ids[0]]['image']).parents[2]
    index=json.loads((d/'clip_index.json').read_text(encoding='utf8'))
    expected={(clip,k) for clip,indices in index['clips'].items() for k in indices}
    actual={(Path(rows[i]['image']).parents[1].name,int(Path(rows[i]['image']).stem.split('_')[1])) for i in ids}
    print(name,len(actual),len(expected),len(actual-expected))
ck=torch.load('last.pt',map_location='cpu',weights_only=False)
m=build();m.load_state_dict(ck['net'])
print(ck['state']['epoch'],ck['state']['seen'])
ids=[i for name,g in groups.items() if rows[g[0]]['split']=='train' for i in g[::25]]
result=evaluate(m,ids,'atlas')
print(result)
write('train_sample.json',dict(epoch=ck['state']['epoch'],seen=ck['state']['seen'],sample=result))
