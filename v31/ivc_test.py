from train import *
import subprocess

O = base / "ivc"
O.mkdir(exist_ok=True)
a = SegFormer()
a.load_state_dict(torch.load(v2 / "best.pt", map_location="cpu", weights_only=True))
a.cuda().eval()
b = build()
b.load_state_dict(
    torch.load(
        os.getenv("V31_WEIGHTS", "best.pt"), map_location="cpu", weights_only=True
    )
)
b.eval()


@torch.no_grad()
def infer(xs):
    x = torch.from_numpy(np.stack(xs)).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
    with torch.autocast("cuda"):
        return np.stack(
            [(a(x)[:, 0] > 0).cpu().numpy(), (b(x).argmax(1) == 1).cpu().numpy()], 1
        )


def draw(im, y, col=(255, 155, 0)):
    out = im.copy()
    out[y] = 0.45 * out[y] + 0.55 * np.array(col)
    cv2.drawContours(
        out,
        cv2.findContours(y.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ],
        -1,
        col,
        2,
    )
    return out


def panel(ims, titles):
    pics = []
    for im, s in zip(ims, titles):
        x = cv2.resize(im, (400, 240))
        x = cv2.copyMakeBorder(x, 36, 0, 0, 0, 0, value=(40, 26, 14))
        cv2.putText(x, s, (10, 25), 0, 0.61, (245, 245, 245), 1, cv2.LINE_AA)
        pics.append(x)
    return np.hstack(pics)


def save(key, pics, fps=15):
    h, w = pics[0].shape[:2]
    pr = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(O / (key + ".mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    for pic in pics:
        pr.stdin.write(pic.tobytes())
    pr.stdin.close()
    assert pr.wait() == 0
    cv2.imwrite(
        str(O / (key + ".jpg")),
        np.vstack([pics[len(pics) * k // 6] for k in (1, 3, 5)]),
    )


def read(p):
    y = np.asarray(Image.open(p))
    if not (y == 11).any():
        return
    im = cv2.imread(str(p.parent.parent / "images" / (p.stem + ".jpg")))
    return cv2.resize(im, (640, 384), interpolation=3), cv2.resize(
        y, (640, 384), interpolation=0
    ) == 11


if __name__ == "__main__":
    for key in ["SbqubK1FX50", "TJNzaGq4l1I", "X2n2mJxEwKs"]:
        paths = sorted(atlas.glob("*/*/" + key + "/*/masks/*.png"))
        rows = []
        pics = []
        with ThreadPoolExecutor(5) as pool:
            for i in range(0, len(paths), 12):
                batch = [
                    (p, r)
                    for p, r in zip(
                        paths[i : i + 12], pool.map(read, paths[i : i + 12])
                    )
                    if r is not None
                ]
                if not batch:
                    continue
                for (p, (im, y)), pred in zip(batch, infer([r[0] for _, r in batch])):
                    rows.append(
                        [
                            p.stem,
                            y.sum(),
                            *(int(z) for q in pred for z in (q.sum(), (q & y).sum())),
                        ]
                    )
                    pics.append(
                        panel(
                            [
                                im,
                                draw(im, y, [70, 220, 60]),
                                *[draw(im, q) for q in pred],
                            ],
                            [p.stem, "ATLAS vena cava", "V2 vein", "V3.1 vein"],
                        )
                    )
        if not rows:
            raise ValueError("Missing annotated frames for " + key)
        with open(O / (key + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "gt", "v2", "tp2", "v31", "tp31"])
            w.writerows(rows)
        mat = np.array([r[1:] for r in rows])
        print(
            key,
            len(rows),
            [
                (
                    int((mat[:, j + 1] > 0).sum()),
                    float(2 * mat[:, j + 1].sum() / (mat[:, 0] + mat[:, j]).sum()),
                    float(mat[:, j + 1].sum() / mat[:, 0].sum()),
                )
                for j in (1, 3)
            ],
            flush=True,
        )
        save(key, pics)
