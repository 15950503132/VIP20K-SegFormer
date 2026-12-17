from ivc_test import *

for key, start, end in [("10389522", 203, 241), ("12490690", 346, 368)]:
    cap = cv2.VideoCapture(
        str(Path(os.getenv("IVC_VIDEO_DIR", O)) / ("ext" + key + ".mp4"))
    )
    if not cap.isOpened():
        raise FileNotFoundError(key)
    fps = cap.get(5)
    first = round(start * fps)
    cap.set(1, first)
    pics = []
    stats = []
    batch = []
    for i in range(first, round(end * fps)):
        ok, x = cap.read()
        assert ok
        if (i - first) % 2:
            continue
        x = x[:, 120:840] if key == "10389522" else x[60:660, 88:1060]
        batch.append((i, cv2.resize(x, (640, 384), interpolation=3)))
        if len(batch) == 8 or i + 2 >= round(end * fps):
            for (idx, im), pred in zip(batch, infer([r[1] for r in batch])):
                stats.append([idx / fps, *[q.mean() for q in pred]])
                pics.append(
                    panel(
                        [im, *[draw(im, q) for q in pred]],
                        [f"PMC{key}   {idx / fps:.1f}s", "V2 vein", "V3.1 vein"],
                    )
                )
            batch = []
    cap.release()
    save("test" + key, pics, fps / 2)
    np.savetxt(
        O / ("test" + key + ".csv"),
        stats,
        delimiter=",",
        header="seconds,v2_fraction,v31_fraction",
    )
    print(key, len(pics), np.mean(np.array(stats)[:, 1:], axis=0), flush=True)
