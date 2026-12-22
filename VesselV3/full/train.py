from prepare import *
import torch, msvcrt, math, random
from v2 import SegFormer
from torch import nn
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
from collections import deque

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
B = 8
ACC = 1
EPOCHS = 50
PATIENCE = 8


def keep_awake():
    power = ctypes.create_string_buffer(12)
    ac = ctypes.windll.kernel32.GetSystemPowerStatus(power) and power.raw[0] == 1
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if ac else 0x80000000)


def write(name, obj):
    p = Path(name + ".tmp")
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    for attempt in range(10):
        try:
            os.replace(p, name)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1)


def save(name, obj):
    torch.save(obj, name + ".tmp")
    os.replace(name + ".tmp", name)


def log(*s):
    t = time.strftime("%Y-%m-%d %H:%M:%S") + " " + " ".join(map(str, s))
    print(t, flush=True)
    with open("train.log", "a", encoding="utf8") as f:
        print(t, file=f)


def build():
    m = SegFormer()
    m.load_state_dict(torch.load(v2 / "best.pt", map_location="cpu", weights_only=True))
    old = m.head[-1]
    m.head[-1] = nn.Conv2d(64, 3, 1)
    with torch.no_grad():
        h = m.head[-1]
        h.weight[0].zero_()
        h.bias[0].zero_()
        h.weight[1].copy_(old.weight[0])
        h.bias[1].copy_(old.bias[0])
        h.weight[2].mul_(0.2)
        h.bias[2] = -3.0
    return m.cuda()


def objective(z, y, vipbatch):
    valid = y != 255
    safe = y.masked_fill(~valid, 0)
    prob = z.softmax(1)
    if vipbatch:
        # Non-vein pixels can be either background or artery.
        groups = torch.stack((torch.logaddexp(z[:, 0], z[:, 2]), z[:, 1]), 1)
        ce = F.cross_entropy(groups, safe, reduction="none")
    else:
        ce = F.cross_entropy(z, safe, reduction="none")
    weights = (1 + 3 * (safe > 0)) * valid
    value = (ce * weights).sum() / weights.sum().clamp_min(1)
    terms = []
    for k in [1] if vipbatch else [1, 2]:
        p = prob[:, k] * valid
        t = y == k
        terms.append(
            (1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)) * (t.sum() > 0)
        )
    return value + sum(terms) / len(terms)


def getbatch(ids, train):
    buf = np.empty((len(ids), 384, 640, 4), np.uint8)
    for j, i in enumerate(ids):
        buf[j] = frames[i]
    return torch.from_numpy(buf)


def stream(groups, train):
    q = deque()
    for ids in groups:
        q.append((ids, pool.submit(getbatch, ids, train)))
        if len(q) >= 10:
            ii, f = q.popleft()
            yield ii, f.result()
    for ii, f in q:
        yield ii, f.result()


def tensors(cpu, train):
    a = cpu.cuda().permute(0, 3, 1, 2)
    x = a[:, :3].float() / 127.5 - 1
    y = a[:, 3].long()
    if train:
        if random.random() < 0.5:
            x, y = x.flip(3), y.flip(2)
        x = (
            x * random.uniform(0.84, 1.16)
            + random.uniform(-0.13, 0.13)
            + (torch.rand(len(x), 3, 1, 1, device="cuda") - 0.5) * 0.1
        ).clamp(-1, 1)
        if random.random() < 0.55:
            ang = random.uniform(-0.28, 0.28)
            scale = random.uniform(0.85, 1.13)
            c = scale * math.cos(ang)
            s = scale * math.sin(ang)
            a = torch.tensor(
                [
                    [c, -s * 0.6, random.uniform(-0.12, 0.12)],
                    [s / 0.6, c, random.uniform(-0.12, 0.12)],
                ],
                device="cuda",
            ).repeat(len(x), 1, 1)
            g = F.affine_grid(a, x.shape, align_corners=False)
            x = F.grid_sample(x, g, padding_mode="reflection", align_corners=False)
            y = F.grid_sample(
                y[:, None].float(),
                g,
                mode="nearest",
                padding_mode="reflection",
                align_corners=False,
            )[:, 0].long()
    return x.contiguous(), y


def batches(ids):
    return [ids[i : i + B] for i in range(0, len(ids), B)]


def schedule(epoch):
    rng = random.Random(900 + epoch)
    groups = []
    for src in ["vip", "atlas"]:
        ids = sets["train", src].copy()
        rng.shuffle(ids)
        groups += batches(ids)
    rng.shuffle(groups)
    assert sorted(i for g in groups for i in g) == sorted(
        sets["train", "atlas"] + sets["train", "vip"]
    )
    return groups


@torch.no_grad()
def evaluate(net, ids, src):
    net.eval()
    stats = {k: [] for k in ([1] if src == "vip" else [1, 2])}
    for ii, cpu in stream(batches(ids), False):
        x, y = tensors(cpu, False)
        with torch.autocast("cuda"):
            z = net(x)
        # Match V2 output sampling at 320 x 192.
        pred = z[:, :, ::2, ::2].float().argmax(1)
        y = y[:, ::2, ::2]
        for k in stats:
            t = y == k
            q = (pred == k) & (y != 255)
            a, b, c = [u.sum((1, 2)) for u in (q & t, q, t)]
            other = (q & (y == 3 - k)).sum((1, 2))
            stats[k].append(torch.stack([a, b, c, other], 1).cpu().numpy())
    result = {}
    for k, st in stats.items():
        arr = np.concatenate(st).astype(float)
        t, p, g, conf = arr.sum(0)
        small = (arr[:, 2] > 0) & (arr[:, 2] < 0.01 * 320 * 192)
        dice = 2 * arr[:, 0] / np.maximum(1, arr[:, 1] + arr[:, 2])
        result["vein" if k == 1 else "artery"] = dict(
            frames=len(arr),
            positive=int((arr[:, 2] > 0).sum()),
            dice=2 * t / max(1, p + g),
            precision=t / max(1, p),
            recall=t / max(1, g),
            small_dice=float(dice[small].mean()) if small.any() else None,
            small_n=int(small.sum()),
            other_class_pixels=int(conf) if src == "atlas" else None,
            pred_pixels=int(p),
            gt_pixels=int(g),
        )
    return result


def run():
    global frames, sets, rows, pool
    lock = open("train.lock", "a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    torch.manual_seed(91)
    rows = list(csv.DictReader(open("pairs.csv", encoding="utf-8-sig")))
    fingerprint = hashlib.sha256(
        Path("pairs.csv").read_bytes() + Path("labels.txt").read_bytes()
    ).hexdigest()
    frames = np.memmap(
        "frames.uint8", mode="r", dtype=np.uint8, shape=(len(rows), 384, 640, 4)
    )
    labels = np.loadtxt("labels.txt", dtype=int)
    assert len(labels) == len(rows)
    sets = {}
    for i, r in enumerate(rows):
        if labels[i, 2]:
            sets.setdefault((r["split"], r["source"]), []).append(i)
    pool = ThreadPoolExecutor(3)
    counts = {"/".join(k): len(v) for k, v in sets.items()}
    log("V3.1", torch.cuda.get_device_name(), counts)
    net = build()
    opt = torch.optim.AdamW(
        [
            {"params": net.enc.parameters(), "lr": 1e-5},
            {"params": net.proj.parameters(), "lr": 3e-5},
            {"params": net.head.parameters(), "lr": 1e-4},
        ],
        weight_decay=0.01,
    )
    sc = torch.amp.GradScaler("cuda", init_scale=1024)
    state = dict(
        epoch=1,
        offset=0,
        best=-1.0,
        wait=0,
        history=[],
        loss_sum=0.0,
        seen=0,
        signature=fingerprint,
    )
    if Path("last.pt").exists():
        ck = torch.load("last.pt", map_location="cpu", weights_only=False)
        state = ck["state"]
        assert state["signature"] == fingerprint
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sc.load_state_dict(ck["scale"])
        log("resume", state["epoch"], state["offset"])

    def checkpoint():
        save(
            "last.pt",
            dict(
                state=state,
                net=net.state_dict(),
                opt=opt.state_dict(),
                scale=sc.state_dict(),
            ),
        )

    def status(phase, **kw):
        keep_awake()
        write(
            "progress.json",
            dict(
                phase=phase,
                time=time.strftime("%Y-%m-%d %H:%M:%S"),
                epoch=state["epoch"],
                best=state["best"],
                wait=state["wait"],
                counts=counts,
                **kw,
            ),
        )

    while state["epoch"] <= EPOCHS and state["wait"] < PATIENCE:
        ep = state["epoch"]
        groups = schedule(ep)
        n = len(groups)
        start = state["offset"]
        net.train()
        for mod in net.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        seen0 = state["seen"]
        status("train", seen=seen0, batches=n)
        for j, (ids, cpu) in enumerate(stream(groups[start:], True), start):
            if j % ACC == 0:
                random.seed(ep * 100000 + j)
                torch.manual_seed(ep * 100000 + j)
                denom = sum(len(b) for b in groups[j : j + ACC])
            x, y = tensors(cpu, True)
            with torch.autocast("cuda"):
                z = net(x)
            l = objective(z.float(), y, rows[ids[0]]["source"] == "vip")
            v = l.item()
            if not math.isfinite(v):
                raise ValueError("non-finite loss")
            sc.scale(l * len(ids) / denom).backward()
            state["seen"] += len(ids)
            state["loss_sum"] += v * len(ids)
            if (j + 1) % ACC == 0 or j + 1 == n:
                sc.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                sc.step(opt)
                sc.update()
                opt.zero_grad(set_to_none=True)
                state["offset"] = j + 1
                if j + 1 in [4, 40] or (j + 1) % 50 == 0 or j + 1 == n:
                    rate = (state["seen"] - seen0) / max(0.01, time.time() - t0)
                    mean = state["loss_sum"] / state["seen"]
                    log(
                        ep,
                        j + 1,
                        n,
                        state["seen"],
                        round(mean, 5),
                        round(rate, 2),
                        "img/s",
                    )
                    status("train", seen=state["seen"], batches=n, loss=mean, rate=rate)
                if (j + 1) % 250 == 0 or j + 1 == n or j + 1 == 40:
                    checkpoint()
        status("validation", seen=state["seen"])
        vipscore = evaluate(net, sets["val", "vip"], "vip")
        atlas_score = evaluate(net, sets["val", "atlas"], "atlas")
        metric = float(
            np.mean(
                [
                    vipscore["vein"]["dice"],
                    atlas_score["vein"]["dice"],
                    atlas_score["artery"]["dice"],
                ]
            )
        )
        summary = dict(
            epoch=ep,
            train_loss=state["loss_sum"] / state["seen"],
            vip=vipscore,
            atlas=atlas_score,
            selection=metric,
        )
        state["history"].append(summary)
        write("history.json", state["history"])
        log(
            "validation",
            ep,
            metric,
            vipscore["vein"]["dice"],
            atlas_score["vein"]["dice"],
            atlas_score["artery"]["dice"],
        )
        if metric > state["best"] + 1e-4:
            save("best.pt", net.state_dict())
            state.update(best=metric, wait=0, best_epoch=ep)
        else:
            state["wait"] += 1
        if state["wait"] in (3, 6):
            for g in opt.param_groups:
                g["lr"] *= 0.5
        state.update(epoch=ep + 1, offset=0, seen=0, loss_sum=0.0)
        checkpoint()
    net.load_state_dict(torch.load("best.pt", map_location="cpu", weights_only=True))
    result = {"best_epoch": state["best_epoch"]}
    for key in [("test", "vip"), ("test", "atlas"), ("kidney_holdout", "atlas")]:
        status("test", subset=str(key))
        result["/".join(key)] = evaluate(net, sets[key], key[1])
        write("results.json", result)

    def kidney_vessel(i):
        with Image.open(rows[i]["mask"]) as mask:
            y = np.asarray(mask)
            return (y == 32).any() and np.isin(y, [2, 3, 10, 11]).any()

    region = [i for i in sets["kidney_holdout", "atlas"] if kidney_vessel(i)]
    assert len(region) == 85
    result["kidney85"] = evaluate(net, region, "atlas")
    write("results.json", result)
    status("done", best_epoch=state["best_epoch"])
    log("DONE", state["best_epoch"])


if __name__ == "__main__":
    import traceback

    try:
        keep_awake()
        run()
    except Exception:
        log(traceback.format_exc())
        raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
