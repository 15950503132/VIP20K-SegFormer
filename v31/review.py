from prepare import *
from collections import Counter

R = list(csv.DictReader(open("pairs.csv", encoding="utf-8-sig")))
L = np.loadtxt("labels.txt", dtype=int)
F = np.memmap("frames.uint8", mode="r", dtype=np.uint8, shape=(len(R), 384, 640, 4))
c = Counter()
d = Counter()
miss = Counter()
with open("review.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["split", "video", "class", "pixels", "dark", "raw_ids", "image", "mask"]
    )
    for i, r in enumerate(R):
        if r["source"] != "atlas":
            continue
        for k in (1, 2):
            size = L[i, k - 1]
            if not size:
                continue
            y = F[i, :, :, 3] == k
            key = (r["split"], k)
            c[key] += 1
            if not y[::2, ::2].any():
                miss[key] += 1
            px = F[i, :, :, :3][y]
            dark = int((px.max(1) <= 12).sum())
            if dark >= 0.5 * size:
                with Image.open(r["mask"]) as a:
                    raw = cv2.resize(np.asarray(a), (640, 384), interpolation=0)
                w.writerow(
                    [
                        r["split"],
                        r["case"],
                        k,
                        size,
                        dark,
                        str(np.unique(raw[y])),
                        r["image"],
                        r["mask"],
                    ]
                )
                d[key] += 1
print(c, d, miss)
