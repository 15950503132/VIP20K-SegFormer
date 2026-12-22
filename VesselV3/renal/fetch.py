import httpx,concurrent.futures,re,pathlib,cv2
def get(row):
 i,n=row
 base=f'https://pmc-oa-opendata.s3.amazonaws.com/PMC{i}.1/'
 with httpx.Client(timeout=90) as client:
  meta=client.get(base+f'PMC{i}.1.json')
  print(meta.text[:600],flush=True)
  p=pathlib.Path(n)
  with client.stream('GET',base+n) as r:
   r.raise_for_status()
   with p.open('wb') as f:
    for data in r.iter_bytes():f.write(data)
  print(n,p.stat().st_size,flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(get,[(6397929,'icu-60-99-s001.wmv'),(11551323,'mmc1.mp4')]))
