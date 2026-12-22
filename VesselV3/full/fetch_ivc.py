import httpx,re,concurrent.futures
def go(i):
 u=f'https://pmc-oa-opendata.s3.amazonaws.com/PMC{i}.1/'
 try:
    r=httpx.get(u+f'PMC{i}.1.xml',timeout=25,trust_env=False)
    files=set(re.findall(r'href="([\w.-]+\.(?:mp4|avi|wmv|mov))"',r.text,re.I))
    print(i,r.status_code,files,flush=True)
    if files:
        f=sorted(files)[0]
        with httpx.stream('GET',u+f,timeout=90,trust_env=False) as resp:
            resp.raise_for_status()
            with open('ivc/'+str(i)+f[-4:],'wb') as h:
                for c in resp.iter_bytes():h.write(c)
        print(i,'done')
 except Exception as e:print(i,str(e))
with concurrent.futures.ThreadPoolExecutor(4) as p:list(p.map(go,[10909593,12490690,10389522,5006791]))
