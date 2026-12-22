import csv, json, os, hashlib, time, ctypes
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import cv2, numpy as np

base = Path(__file__).resolve().parent
os.chdir(base)
atlas = Path(
    os.getenv("ATLAS_ROOT", base.parents[1] / "data" / "ATLAS-120K" / "annotations")
)
v2 = Path(os.getenv("V2_ROOT", base.parents[1] / "v2"))
vip = Path(os.getenv("VIP_ROOT", base.parents[1] / "data" / "archive"))
# Keep the original cohort fixed even when additional videos have been downloaded.
cohort = set(
    "ibPeqahGcSo 6qb-oFqRjbE SbqubK1FX50 ZQmRKPkyB3Q EjKZ3ddx8eY MIFNpGu1cC8 HAaMkM113Jw pfMlLui0jhA 5YDMlxTl0k8 rclg8c8dQ1Q EKQDBj7u0-c s8k98gGeFf0".split()
)
cv2.setNumThreads(1)


def enumerate_data():
    for split, pairs in json.load(open(v2 / "split.json")).items():
        for x, y in pairs:
            yield split, "vip", "/".join(x.split("/")[:4]), str(vip / x), str(vip / y)
    for d in sorted(atlas.glob("*/*/*")):
        if d.name not in cohort or not d.is_dir():
            continue
        split = {"5YDMlxTl0k8": "kidney_holdout", "pfMlLui0jhA": "val"}.get(
            d.name, d.parents[1].name
        )
        for x in sorted(d.glob("*/images/*.jpg")):
            y = x.parent.parent / "masks" / (x.stem + ".png")
            if y.is_file():
                yield split, "atlas", d.name, str(x), str(y)


def decode(r):
    split, src, vid, x, y = r
    im = cv2.imdecode(np.fromfile(x, np.uint8), 1)
    with Image.open(y) as mk:
        assert mk.mode in ("L", "P"), (mk.mode, y)
        lab = np.asarray(mk)
    assert im.shape[:2] == lab.shape, y
    if src == "vip":
        assert lab.max() <= 1
    else:
        lut = np.zeros(256, np.uint8)
        lut[[2, 11, 15, 37]] = 1
        lut[[3, 10]] = 2
        lut[[42, 255]] = 255
        assert lab.max() <= 46 or lab.max() == 255
        lab = lut[lab]
    out = np.empty((384, 640, 4), np.uint8)
    out[:, :, :3] = cv2.resize(im, (640, 384), interpolation=cv2.INTER_AREA)
    out[:, :, 3] = cv2.resize(lab, (640, 384), interpolation=0)
    return out


if __name__ == "__main__":
    rows = list(enumerate_data())
    from collections import Counter

    if {r[2] for r in rows if r[1] == "atlas"} != cohort or len(rows) != 47756:
        raise ValueError("Incomplete V3.1 cohort. Check ATLAS_ROOT and VIP_ROOT.")
    print(Counter((s, k) for s, k, *_ in rows), flush=True)
    assert len({(r[1], r[2]) for r in rows}) == len({r[:3] for r in rows})
    assert len(set(r[3] for r in rows)) == len(rows)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    with open("pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "source", "case", "image", "mask"])
        w.writerows(rows)
    with (
        ThreadPoolExecutor(6) as pool,
        open("cache.tmp", "wb") as out,
        open("labels.tmp", "w") as info,
    ):
        for j in range(0, len(rows), 100):
            for a in pool.map(decode, rows[j : j + 100]):
                out.write(a)
                z = a[:, :, 3]
                print(
                    int((z == 1).sum()),
                    int((z == 2).sum()),
                    int((z != 255).sum()),
                    file=info,
                )
            if j % 1000 == 0:
                print(time.strftime("%T"), j + 100, len(rows), flush=True)
    os.replace("cache.tmp", "frames.uint8")
    os.replace("labels.tmp", "labels.txt")
    print("OK", len(rows))
