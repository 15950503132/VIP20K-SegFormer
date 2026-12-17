import train as t
from train import *
from collections import defaultdict

rows = list(csv.DictReader(open("pairs.csv", encoding="utf-8-sig")))
t.frames = np.memmap(
    "frames.uint8", mode="r", dtype=np.uint8, shape=(len(rows), 384, 640, 4)
)
t.pool = ThreadPoolExecutor(3)
groups = defaultdict(list)
for i, r in enumerate(rows):
    if r["source"] == "atlas":
        groups[r["case"]].append(i)
m = build()
m.load_state_dict(torch.load("best.pt", map_location="cpu", weights_only=True))
out = {}
for name, g in groups.items():
    if rows[g[0]]["split"] == "kidney_holdout":
        continue
    out[name] = evaluate(m, g, "atlas")
    print(name, [(k, round(s["dice"], 4)) for k, s in out[name].items()], flush=True)
    write("byvideo.json", out)
