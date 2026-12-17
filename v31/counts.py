from prepare import *
from collections import defaultdict

rows = list(csv.DictReader(open("pairs.csv", encoding="utf-8-sig")))
labs = np.loadtxt("labels.txt", dtype=int)
stats = defaultdict(list)
assert len(rows) == len(labs) == Path("frames.uint8").stat().st_size // 983040
for r, l in zip(rows, labs):
    stats[r["split"] + "/" + r["source"]].append(l)
out = {}
for key, ll in stats.items():
    a = np.asarray(ll)
    out[key] = dict(
        total=len(a),
        valid=int(sum(a[:, 2] > 0)),
        vein=int(sum(a[:, 0] > 0)),
        artery=int(sum(a[:, 1] > 0)) if "atlas" in key else None,
    )
    print(key, out[key])
Path("counts.json").write_text(json.dumps(out, indent=2))
