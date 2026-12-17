import random, json, csv, numpy as np

rows = list(csv.DictReader(open("pairs.csv", encoding="utf-8-sig")))
l = np.loadtxt("labels.txt", dtype=int)
train = [
    i for i, r in enumerate(rows) if r["split"] == "train" and r["source"] == "atlas"
]
res = np.zeros(4, int)
for ep in range(1, 13):
    rng = random.Random(900 + ep)
    vip = list(range(14542))
    rng.shuffle(vip)
    a = train.copy()
    rng.shuffle(a)
    for i in range(0, len(a), 8):
        y = l[a[i : i + 8], :2].sum(0) > 0
        res += np.array([1, not y[0], not y[1], not y.any()])
print("batches", res, res / res[0])
scores = json.load(open("byvideo.json"))
for k in ["vein", "artery"]:
    s = [scores[name][k] for name in set(rows[i]["case"] for i in train)]
    print(
        k,
        sum(q["dice"] * (q["pred_pixels"] + q["gt_pixels"]) for q in s)
        / sum(q["pred_pixels"] + q["gt_pixels"] for q in s),
    )
print(
    "edge samples", sum(int(r["samples"]) for r in csv.DictReader(open("audit17.csv")))
)
print("gt masses", l[train, :2].sum(0))
