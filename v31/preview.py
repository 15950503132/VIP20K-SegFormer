from train import *
from PIL import ImageDraw, ImageFont


def overlay(x, y):
    x = x.copy()
    for k, c in [(1, [255, 160, 0]), (2, [25, 65, 255])]:
        region = y == k
        x[region] = 0.42 * x[region] + 0.58 * np.array(c)
        cv2.drawContours(
            x,
            cv2.findContours(
                region.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0],
            -1,
            c,
            2,
        )
    return x


@torch.no_grad()
def preview():
    rows = list(csv.DictReader(open("pairs.csv", encoding="utf-8-sig")))
    labs = np.loadtxt("labels.txt", dtype=int)
    ids = [
        i for i, r in enumerate(rows) if r["source"] == "atlas" and r["split"] == "val"
    ]
    # Fixed temporal bins, nearest positive frame to center. Independent of predictions.
    picked = []
    for part in np.array_split(ids, 6):
        pos = [i for i in part if labs[i, :2].sum() > 0]
        picked.append(int(min(pos or list(part), key=lambda i: abs(i - np.mean(part)))))
    f = np.memmap(
        "frames.uint8", mode="r", dtype=np.uint8, shape=(len(rows), 384, 640, 4)
    )
    net = build().eval()
    net.load_state_dict(torch.load("best.pt", map_location="cpu", weights_only=True))
    h = json.loads(Path("history.json").read_text())
    epoch = max(h, key=lambda x: x["selection"])["epoch"]
    a = f[picked]
    x, y = tensors(torch.from_numpy(a), False)
    with torch.autocast("cuda"):
        z = net(x)
    pred = z.argmax(1).cpu().numpy()
    sheet = Image.new("RGB", (1440, 6 * 294 + 76), "#101923")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    for j, title in enumerate(
        ["原图  ·  ATLAS 验证集", "人工标注", "模型预测  ·  第 %d 轮最佳权重" % epoch]
    ):
        draw.text((j * 480 + 10, 8), title, font=font, fill="white")
    draw.text((490, 40), "蓝色  静脉", font=font, fill="#42adff")
    draw.text((680, 40), "红色  动脉", font=font, fill="#ff6650")
    for j, i in enumerate(picked):
        raw = a[j, :, :, :3]
        for k, im in enumerate(
            (raw, overlay(raw, a[j, :, :, 3]), overlay(raw, pred[j]))
        ):
            sheet.paste(
                Image.fromarray(im[:, :, ::-1]).resize((478, 287)),
                (k * 480, 76 + j * 294),
            )
    sheet.save("val_epoch%02d.jpg" % epoch, quality=94)
    sheet.resize((600, 767)).save("thumbnail.jpg")
    Path("preview_frames.json").write_text(
        json.dumps([rows[i] for i in picked], indent=2)
    )


if __name__ == "__main__":
    preview()
