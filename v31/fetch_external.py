import httpx, concurrent.futures, os, time
from pathlib import Path

c = httpx.Client(timeout=45)
os.chdir(Path(__file__).resolve().parent)
Path("ivc").mkdir(exist_ok=True)
for key, size, name in [
    ("10389522", 96981790, "js9-109-1594-s002.mp4"),
    ("12490690", 215761005, "mmc2.mp4"),
]:
    u = "https://pmc-oa-opendata.s3.amazonaws.com/PMC" + key + ".1/" + name
    if Path("ivc/ext" + key + ".mp4").exists():
        continue

    def part(i):
        end = min(i + 4000000, size) - 1
        for retry in range(4):
            try:
                r = c.get(u, headers={"Range": f"bytes={i}-{end}"})
                assert r.status_code == 206 and len(r.content) == end - i + 1
                return r.content
            except Exception as e:
                if retry == 3:
                    raise

    with (
        concurrent.futures.ThreadPoolExecutor(8) as pool,
        open("ivc/ext" + key + ".tmp", "wb") as f,
    ):
        for j, b in enumerate(pool.map(part, range(0, size, 4000000))):
            f.write(b)
            if j % 5 == 0:
                print(key, j, flush=True)
    os.replace("ivc/ext" + key + ".tmp", "ivc/ext" + key + ".mp4")
