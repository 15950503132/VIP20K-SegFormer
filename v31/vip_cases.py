import train as t
from train import *

rows = list(csv.DictReader(open("pairs.csv", encoding="utf-8-sig")))
t.frames = np.memmap(
    "frames.uint8", mode="r", dtype=np.uint8, shape=(len(rows), 384, 640, 4)
)
t.pool = ThreadPoolExecutor(3)


class Binary(SegFormer):
    def forward(self, x):
        a = super().forward(x)
        return torch.cat((torch.zeros_like(a), a), 1)


out = {}
for version in ("V2", "V3.1"):
    m = Binary().cuda() if version == "V2" else build()
    m.load_state_dict(
        torch.load(
            (v2 if version == "V2" else base) / "best.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    for group in ("LDP", "LPD"):
        ids = [
            i
            for i, r in enumerate(rows)
            if r["split"] == "test" and r["source"] == "vip" and group in r["case"]
        ]
        q = evaluate(m, ids, "vip")["vein"]
        out[version + group] = q
        print(version, group, q["frames"], q["dice"], flush=True)
    write("vip_cases.json", out)
