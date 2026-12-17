from prepare import *
from collections import defaultdict

R = list(csv.DictReader(open("pairs.csv", encoding="utf-8-sig")))
L = np.loadtxt("labels.txt", dtype=int)
F = np.memmap("frames.uint8", mode="r", dtype=np.uint8, shape=(len(R), 384, 640, 4))
G = defaultdict(list)
for i, r in enumerate(R):
    if r["source"] == "atlas":
        G[r["case"]].append(i)


def stat(ids):
    a = L[ids]
    v, b, n = a.T
    return (
        len(ids),
        int((v > 0).sum()),
        int((b > 0).sum()),
        int(((b + v) == 0).sum()),
        round(100 * v.sum() / n.sum(), 4),
        round(100 * b.sum() / n.sum(), 4),
    )


def one(item):
    name, ids = item
    table = {int(Path(R[i]["image"]).stem[6:]): i for i in ids}
    scores = []
    samples = []
    for i in ids[:: max(1, len(ids) // 90)]:
        num = int(Path(R[i]["image"]).stem[6:])
        if not all(num + k in table for k in [-15, 15]):
            continue
        with Image.open(R[i]["mask"]) as mk:
            lab = cv2.resize(np.asarray(mk), (640, 384), interpolation=0)
        tools = (lab == 1).astype("uint8")
        edge = cv2.morphologyEx(tools, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8"))
        edge[:5] = edge[-5:] = 0
        edge[:, :5] = edge[:, -5:] = 0
        if edge.sum() < 150:
            continue

        def match(j):
            im = cv2.cvtColor(F[j, :, :, :3], cv2.COLOR_BGR2GRAY)
            grad = cv2.magnitude(cv2.Sobel(im, 5, 1, 0), cv2.Sobel(im, 5, 0, 1))
            return float(grad[edge > 0].mean())

        scores.append([match(table[num + k]) for k in (-15, 0, 15)])
    a = np.mean(scores, axis=0) if scores else [0, 0, 0]
    for part in np.array_split(ids, 3):
        i = max(part, key=lambda i: L[i, 0] + L[i, 1])
        im = F[i, :, :, :3].copy()
        with Image.open(R[i]["mask"]) as mk:
            lab = cv2.resize(np.asarray(mk), (640, 384), interpolation=0)
        for mask, col in [
            (lab == 1, (0, 255, 255)),
            (F[i, :, :, 3] == 1, (255, 150, 0)),
            (F[i, :, :, 3] == 2, (0, 0, 255)),
        ]:
            cv2.drawContours(
                im,
                cv2.findContours(
                    mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )[0],
                -1,
                col,
                2,
            )
        cv2.putText(
            im,
            name + " " + Path(R[i]["image"]).stem[6:],
            (15, 30),
            0,
            0.8,
            (255, 255, 255),
            2,
        )
        samples.append(cv2.resize(im, (320, 192)))
    return [
        R[ids[0]]["split"],
        name,
        Path(R[ids[0]]["image"]).parents[3].name,
        *stat(ids),
        len(scores),
        *[round(float(x), 1) for x in a],
    ], np.hstack(samples)


with ThreadPoolExecutor(4) as pool, open("audit17.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "split id procedure n v a neither vpct apct samples minus15 same plus15".split()
    )
    ims = []
    for r, im in pool.map(one, G.items()):
        w.writerow(r)
        print(*r, flush=True)
        ims.append(im)
    cv2.imwrite("alignment.jpg", np.vstack(ims))
for src in ("vip", "atlas"):
    ids = [i for i, r in enumerate(R) if r["split"] == "train" and r["source"] == src]
    print(src, stat(ids))
