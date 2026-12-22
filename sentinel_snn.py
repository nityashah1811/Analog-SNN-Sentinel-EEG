"""Analog sentinel SNN for CHB-MIT: hardware-aware training.

    python sentinel_snn.py prep  --data chbmit --cache cache
    python sentinel_snn.py train --cache cache --out runs --hidden 16 --channels 18
    python sentinel_snn.py sweep --cache cache --out runs
    python sentinel_snn.py table --out runs

Progress is saved after every epoch: rerun the same command to continue.

Circuit being modelled (real time, one simulation step = one 256 Hz EEG sample):
    EEG -> 0.5 Hz high-pass -> adaptive delta encoder (up/down spikes per channel)
        -> resistor crossbar -> LIF neurons -> resistor crossbar
        -> ONE leaky capacitor -> comparator against Vref -> wakes the FPGA
All capacitors are discharged at the start of every 4 s window.
Simplification: a hidden neuron fires at most once per 3.9 ms step, so the real
neuron needs a refractory time of about 3.9 ms to match.
"""
import argparse, csv, json, math, re, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from numba import njit
except ImportError:
    print("numba not found: prep will be very slow (pip install numba)")
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

# ---------------------------------------------------------------- settings
FS, WIN_S = 256, 4
WIN = FS * WIN_S
CHANNELS = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
            "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
            "FZ-CZ", "CZ-PZ"]
SAME_PERSON = {"chb21": "chb01"}          # never split these across folds

# encoder
HP_HZ, SCALE_TAU_S, STEP_FRAC, MIN_SCALE_UV, MAX_SPIKES = 0.5, 600.0, 0.3, 2.0, 3
# SCALE_TAU_S must be much longer than a seizure: at 10 s the encoder adapts and hides it
# circuit (SI units)
CAP, R_HID, R_OUT = 100e-9, 1.93e6, 5e6   # tau = 193 ms hidden, 500 ms output
V_SPIKE, PULSE, R_UNIT, LEVELS = 0.2, 100e-6, 15e3, 15   # R = 15k / |level|
V_TH, RAIL = 1.0, 2.5
LEVEL_V = V_SPIKE / R_UNIT * PULSE / CAP  # volts added per spike per weight level
# circuit errors (std dev), redrawn for every training batch = a new chip each time
ERR = dict(weight=0.05, threshold=0.03, leak=0.05, pulse=0.02,
           offset_v=0.02,                 # DC offset from op-amp bias current
           comparator_v=0.005)            # random noise at each threshold decision
# goals
WAKE_BUDGETS = [0.01, 0.02, 0.05, 0.10, 0.20]
MAIN_BUDGET, MAX_DELAY_S = 0.20, 10


# ---------------------------------------------------------------- data prep
def edf_header(path):
    with open(path, "rb") as f:
        h = f.read(256)
        n = int(h[252:256])
        s = f.read(256 * n)
    pos, out = 0, {}
    for name, w in [("label", 16), ("trans", 80), ("dim", 8), ("pmin", 8), ("pmax", 8),
                    ("dmin", 8), ("dmax", 8), ("filt", 80), ("ns", 8)]:
        out[name] = [s[pos + i * w: pos + (i + 1) * w].decode("latin-1").strip() for i in range(n)]
        pos += n * w
    out["header_bytes"], out["rec_s"] = int(h[184:192]), float(h[244:252])
    out["ns"] = [int(x) for x in out["ns"]]
    return out


def read_edf(path):
    """Returns (18, samples) in microvolts, or None if a channel is missing."""
    h = edf_header(path)
    labels = [x.upper().replace(" ", "") for x in h["label"]]
    if any(c not in labels for c in CHANNELS):
        return None
    idx = [labels.index(c) for c in CHANNELS]           # first T8-P8 if duplicated
    if any(round(h["ns"][i] / h["rec_s"]) != FS for i in idx):
        return None
    raw = np.fromfile(path, dtype="<i2", offset=h["header_bytes"])
    per = sum(h["ns"])
    raw = raw[: len(raw) // per * per].reshape(-1, per)
    starts = np.cumsum([0] + h["ns"])
    out = []
    for i in idx:
        pmin, pmax, dmin, dmax = (float(h[k][i]) for k in ("pmin", "pmax", "dmin", "dmax"))
        d = raw[:, starts[i]: starts[i + 1]].reshape(-1).astype(np.float32)
        out.append((d - dmin) * (pmax - pmin) / (dmax - dmin) + pmin)
    return np.stack(out)


@njit
def delta_encode(x, hp, ema, step_frac, min_scale, max_spikes):
    """Causal: only uses past samples, as the analog encoder would."""
    C, T = x.shape
    out = np.zeros((T, C), np.int8)
    for c in range(C):
        prev, y, s, corr = x[c, 0], 0.0, 0.0, 1.0
        ref = 0.0
        for t in range(T):
            y = hp * (y + x[c, t] - prev)
            prev = x[c, t]
            s = ema * s + (1 - ema) * abs(y)
            corr *= ema
            step = step_frac * max(s / (1 - corr), min_scale)
            n = 0
            while y - ref > step and n < max_spikes:
                ref += step
                n += 1
            while y - ref < -step and n > -max_spikes:
                ref -= step
                n -= 1
            out[t, c] = n
    return out


def read_summary(path):
    """{edf name: [[start_s, end_s], ...]} from a chbXX-summary.txt file."""
    res, cur = {}, None
    for line in Path(path).read_text(errors="ignore").splitlines():
        if m := re.search(r"File Name:\s*(\S+)", line):
            cur = m[1]
            res.setdefault(cur, [])
        elif m := re.search(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", line):
            res[cur].append([int(m[1]), None])
        elif m := re.search(r"Seizure\s*\d*\s*End Time:\s*(\d+)", line):
            res[cur][-1][1] = int(m[1])
    return res


def prep(a):
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    enc, tag = dict(hp_hz=HP_HZ, scale_tau_s=SCALE_TAU_S, step_frac=STEP_FRAC,
                    min_scale_uv=MIN_SCALE_UV, max_spikes=MAX_SPIKES), cache / "encoder.json"
    if (json.loads(tag.read_text()) if tag.exists() else {}) != enc and any(cache.glob("*.npy")):
        raise SystemExit(f"{cache} was made with different encoder settings. Use a new --cache folder.")
    tag.write_text(json.dumps(enc))
    seiz = {}
    for s in sorted(Path(a.data).rglob("*-summary.txt")):
        seiz.update(read_summary(s))
    if not seiz:
        raise SystemExit(f"No *-summary.txt files under {a.data}")
    index, skipped = [], []
    edfs = sorted(Path(a.data).rglob("*.edf"))
    hp = 1 / (1 + 2 * math.pi * HP_HZ / FS)
    ema = math.exp(-1 / (SCALE_TAU_S * FS))
    for i, p in enumerate(edfs):
        if p.name not in seiz:
            print(f"  WARNING: {p.name} is not in any summary file; skipped")
            skipped.append(p.name)
            continue
        f = cache / (p.stem + ".npy")
        if not f.exists():
            x = read_edf(p)
            if x is None:
                skipped.append(p.name)
                continue
            tmp = cache / (p.stem + ".tmp.npy")
            np.save(tmp, delta_encode(x.astype(np.float64), hp, ema, STEP_FRAC,
                                      MIN_SCALE_UV, MAX_SPIKES))
            tmp.replace(f)
        index.append(dict(file=f.name, patient=p.name[:5], seizures=seiz[p.name],
                          samples=int(np.load(f, mmap_mode="r").shape[0])))
        if i % 25 == 0:
            print(f"  {i + 1}/{len(edfs)} {p.name}", flush=True)
    (cache / "index.json").write_text(json.dumps(index))
    lost = {n: len(seiz[n]) for n in skipped if seiz.get(n)}
    missing = [n for n in seiz if seiz[n] and not list(cache.glob(Path(n).stem + ".npy"))]
    print(f"{len(index)} recordings, {sum(r['samples'] for r in index) / FS / 3600:.1f} h, "
          f"{sum(len(r['seizures']) for r in index)} seizures")
    print(f"skipped: {skipped}\nseizures lost in skipped files: {lost}")
    print(f"recordings with seizures that are absent from the cache: {missing}")


class Data:
    def __init__(self, cache, patients):
        cache = Path(cache)
        self.recs = [r for r in json.loads((cache / "index.json").read_text())
                     if r["patient"] in patients and r["samples"] >= WIN]
        self.x = [np.load(cache / r["file"], mmap_mode="r") for r in self.recs]

    def get(self, items):
        return torch.from_numpy(np.stack([self.x[r][s: s + WIN] for r, s in items]))

    def grid(self, light=False):
        """All non-overlapping windows. light = seizure files + every 4th other file."""
        return [(r, s) for r, rec in enumerate(self.recs)
                if not light or rec["seizures"] or r % 4 == 0
                for s in range(0, rec["samples"] - WIN + 1, WIN)]

    def label(self, r, s):
        ov = sum(max(0, min(s + WIN, e * FS) - max(s, b * FS)) for b, e in self.recs[r]["seizures"])
        return ov >= WIN / 2

    def sample_epoch(self, rng, ratio, hard):
        pos = []
        for r, rec in enumerate(self.recs):
            for b, e in rec["seizures"]:
                lo, hi = max(0, b * FS - WIN // 2), min(rec["samples"] - WIN, e * FS - WIN // 2)
                if hi <= lo:
                    continue
                k = max(1, round((e - b) / WIN_S))       # random offsets each epoch
                pos += [(r, int(s)) for s in rng.integers(lo, hi, k)]
        pos = [p for p in pos if self.label(*p)]
        p = np.array([rec["samples"] for rec in self.recs], float)
        neg = list(hard)
        while len(neg) < ratio * len(pos):
            r = int(rng.choice(len(p), p=p / p.sum()))
            s = int(rng.integers(0, self.recs[r]["samples"] - WIN + 1))
            if not any(s + WIN > b * FS and s < e * FS for b, e in self.recs[r]["seizures"]):
                neg.append((r, s))
        items = [(q, 1.0) for q in pos] + [(q, 0.0) for q in neg]
        rng.shuffle(items := np.array(items, dtype=object))
        return [((int(q[0]), int(q[1])), y) for q, y in items]


def make_folds(cache, k=5):
    """Patient-wise folds with seizures spread evenly."""
    count = {}
    for r in json.loads((Path(cache) / "index.json").read_text()):
        g = SAME_PERSON.get(r["patient"], r["patient"])
        c = count.setdefault(g, [0, set()])
        c[0] += len(r["seizures"])
        c[1].add(r["patient"])
    folds, load = [[] for _ in range(k)], [0] * k
    for n, pats in sorted(count.values(), key=lambda c: (-c[0], sorted(c[1]))):
        i = min(range(k), key=lambda j: (load[j], len(folds[j])))
        folds[i] += sorted(pats)
        load[i] += n
    return folds


# ---------------------------------------------------------------- model
@torch.jit.script
def simulate(I, beta, off, thr, reset, noise, W2, beta_o, off_o, rail: float, slope: float):
    v = torch.zeros_like(I[0])
    o = torch.zeros(I.shape[1], 1, device=I.device)
    outs, rate = [], torch.zeros(1, device=I.device)
    for t in range(I.shape[0]):
        v = beta * v + I[t] + off
        v = v + (v.clamp(-rail, rail) - v).detach()
        x = v - thr + noise[t]
        g = x / (1.0 + slope * x.abs())                  # surrogate gradient
        spk = g + ((x > 0).to(x.dtype) - g).detach()
        v = v - spk * reset
        o = beta_o * o + spk @ W2 + off_o
        o = o + (o.clamp(-rail, rail) - o).detach()
        outs.append(o)
        rate = rate + spk.mean()
    return torch.stack(outs).squeeze(-1), rate / I.shape[0]


class Sentinel(torch.nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.register_buffer("channels", torch.as_tensor(channels))
        self.w1 = torch.nn.Parameter(torch.randn(2 * len(channels), hidden) * 0.25)
        self.w2 = torch.nn.Parameter(torch.randn(hidden, 1) * 0.4)

    def levels(self, w):
        q = (w.clamp(-1, 1) * LEVELS)
        return q + (q.round() - q).detach()              # 5-bit signed resistors

    def draw_chip(self):
        """One random set of manufacturing errors."""
        d, (i, h) = self.w1.device, self.w1.shape
        g = lambda s, *n: 1 + s * torch.randn(*n, device=d)
        return dict(w1=g(ERR["weight"], i, h), w2=g(ERR["weight"], h, 1),
                    p1=g(ERR["pulse"], i, 1), p2=g(ERR["pulse"], h, 1),
                    thr=g(ERR["threshold"], h), leak=g(ERR["leak"], h), leak_o=g(ERR["leak"], 1),
                    off=ERR["offset_v"] * torch.randn(h, device=d),
                    off_o=ERR["offset_v"] * torch.randn(1, device=d))

    def forward(self, x, chip=None):
        """x: int8 (batch, time, 18), signed spike counts. Returns output voltage (time, batch)."""
        d, h = self.w1.device, self.w1.shape[1]
        x = x.to(d)[:, :, self.channels].float().transpose(0, 1)
        x = torch.cat([x.clamp(min=0), (-x).clamp(min=0)], -1)
        W1, W2 = self.levels(self.w1) * LEVEL_V, self.levels(self.w2) * LEVEL_V
        one = torch.ones(1, device=d)
        c = chip or dict(w1=one, w2=one, p1=one, p2=one, thr=one, leak=one, leak_o=one,
                         off=0 * one, off_o=0 * one)
        beta = torch.exp(-1 / (FS * R_HID * CAP * c["leak"])).expand(h)
        beta_o = torch.exp(-1 / (FS * R_OUT * CAP * c["leak_o"]))
        reset = (V_TH * c["p2"]).reshape(-1).expand(h)   # reset charge follows pulse width
        noise = (ERR["comparator_v"] * torch.randn(x.shape[0], x.shape[1], h, device=d) if chip
                 else torch.zeros(x.shape[0], 1, 1, device=d))
        return simulate(x @ (W1 * c["w1"] * c["p1"]), beta, c["off"] * (1 - beta), V_TH * c["thr"],
                        reset, noise, W2 * c["w2"] * c["p2"], beta_o, c["off_o"] * (1 - beta_o),
                        RAIL, 5.0)

    def cost(self):
        l1, l2 = self.levels(self.w1), self.levels(self.w2)
        return dict(channels=len(self.channels), neurons=self.w1.shape[1],
                    weights=l1.numel() + l2.numel(), resistors=int((l1 != 0).sum() + (l2 != 0).sum()))


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def score(model, data, items, chip=None, bs=2048):
    """Peak output voltage in each window: the FPGA wakes if this passes Vref."""
    return np.concatenate([model(data.get(items[i: i + bs]), chip)[0].amax(0).cpu().numpy()
                           for i in range(0, len(items), bs)])


def metrics(data, items, s, vref):
    """Seizure-level results; events follow the SzCORE rules listed in the logbook."""
    flags = s > vref
    by_rec = {}
    for (r, st), f in zip(items, flags):
        by_rec.setdefault(r, []).append((st // FS, f))
    caught = total = fa = 0
    delays, neg_on, neg_n = [], 0, 0
    for r, w in by_rec.items():
        sz = data.recs[r]["seizures"]
        ev = []
        for t, f in w:
            if not any(t + WIN_S > b and t < e for b, e in sz):
                neg_n += 1
                neg_on += f
            if f:
                if ev and t - ev[-1][1] < 90:
                    ev[-1][1] = t + WIN_S
                else:
                    ev.append([t, t + WIN_S])
        ev = [(a, min(a + 300, e)) for b, e in ev for a in range(b, e, 300)]
        fa += sum(not any(a < e + 60 and z > b - 30 for b, e in sz) for a, z in ev)
        for b, e in sz:
            total += 1
            # stricter than SzCORE: a flagged window must itself overlap the seizure
            hit = [t + WIN_S - b for t, f in w if f and t + WIN_S > b and t < e]
            if hit:
                caught += 1
                delays.append(hit[0])
    hours = len(items) * WIN_S / 3600
    return dict(vref=float(vref), caught=caught, seizures=total, false_alarms=int(fa), hours=hours,
                false_wake_time=float(neg_on / max(neg_n, 1)),
                delays=[float(d) for d in delays])


def vref_for_budget(data, items, s, budget):
    """Most sensitive Vref that keeps false wake time within the budget."""
    neg = np.array([not any(st + WIN > b * FS and st < e * FS for b, e in data.recs[r]["seizures"])
                    for r, st in items])
    return float(np.quantile(s[neg], 1 - budget, method="higher"))


def vref_catch_all(data, items, s):
    """Highest Vref that still catches every seizure."""
    peak = {}
    for (r, st), v in zip(items, s):
        for k, (b, e) in enumerate(data.recs[r]["seizures"]):
            if st + WIN > b * FS and st < e * FS:
                peak[r, k] = max(peak.get((r, k), -9), v)
    return float(min(peak.values())) - 1e-4


def val_score(data, items, s):
    """Sensitivity averaged over wake budgets; AUPRC breaks ties."""
    sens = []
    for b in WAKE_BUDGETS[:4]:
        m = metrics(data, items, s, vref_for_budget(data, items, s, b))
        sens.append(m["caught"] / max(m["seizures"], 1))
    y = np.array([data.label(*i) for i in items])
    o = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[o])
    ap = float((tp / np.arange(1, len(y) + 1))[y[o]].mean()) if y.any() else 0.0
    return float(np.mean(sens)) + 0.1 * ap, sens, ap


# ---------------------------------------------------------------- training
def train_fold(a, folds, k, hidden, channels, out):
    out.mkdir(parents=True, exist_ok=True)
    test_p, val_p = folds[k], folds[(k + 1) % len(folds)]
    train_p = [p for i, f in enumerate(folds) if i not in (k, (k + 1) % len(folds)) for p in f]
    settings = dict(test=test_p, val=val_p, train=train_p, channels=list(channels), hidden=hidden,
                    **{n: getattr(a, n) for n in ("epochs", "patience", "batch", "lr", "neg_ratio",
                                                  "pos_weight", "rate_penalty", "chips", "seed")})

    def check(old):
        diff = [n for n in settings if old.get(n) != settings[n]]
        if diff:
            raise SystemExit(f"{out} was made with different settings ({', '.join(diff)}). "
                             "Use a new --out folder.")
    done, ckpt = out / "result.json", out / "checkpoint.pt"
    if done.exists():
        res = json.loads(done.read_text())
        check(res["settings"])
        return res
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed + k)
    rng = np.random.default_rng(a.seed + k)
    tr, va = Data(a.cache, train_p), Data(a.cache, val_p)
    model = Sentinel(channels, hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, a.lr * 0.05)
    light = va.grid(light=True)
    best, wait, hard, start = -1, 0, [], 0
    print(f"\n[{out}] test={test_p} val={val_p}", flush=True)
    if ckpt.exists():
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        check(c["settings"])
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        rng.bit_generator.state = c["rng"]
        torch.set_rng_state(c["torch_rng"])
        best, wait, hard, start = c["best"], c["wait"], c["hard"], c["epoch"]
        print(f"  resuming after epoch {start}", flush=True)
    for ep in range(start, a.epochs):
        if wait >= a.patience:
            break
        t0, tot, negs = time.time(), 0.0, []
        items = tr.sample_epoch(rng, a.neg_ratio, hard)
        for i in range(0, len(items), a.batch):
            b = items[i: i + a.batch]
            y = torch.tensor([q[1] for q in b], device=dev)
            vo, rate = model(tr.get([q[0] for q in b]), model.draw_chip())
            peak = vo.topk(16, dim=0).values.mean(0)     # smooth stand-in for the maximum
            loss = F.binary_cross_entropy_with_logits(
                3 * (peak - V_TH), y, pos_weight=torch.tensor(a.pos_weight, device=dev))
            opt.zero_grad()
            (loss + a.rate_penalty * rate.sum()).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                model.w1.clamp_(-1, 1)
                model.w2.clamp_(-1, 1)
            tot += loss.item() * len(b)
            negs += [(p, q[0]) for p, q in zip(peak.tolist(), b) if q[1] == 0]
        negs.sort(key=lambda n: -n[0])                   # hardest false alarms come back
        hard = [q for _, q in negs[: len(negs) // 5]]
        sched.step()
        v, sens, ap = val_score(va, light, score(model, va, light))
        print(f"  ep {ep + 1:2d} loss {tot / len(items):.3f} | val sens @1/2/5/10% wake "
              + "/".join(f"{x:.2f}" for x in sens)
              + f" AUPRC {ap:.3f} | spikes/step {rate.item():.3f} | {time.time() - t0:.0f}s", flush=True)
        if v > best:
            best, wait = v, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            wait += 1
        tmp = out / "checkpoint.tmp"                     # swap in whole, never half-written
        torch.save(dict(settings=settings, model=model.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(), best=best, wait=wait, hard=hard,
                        epoch=ep + 1), tmp)
        tmp.replace(ckpt)

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    vi = va.grid()
    vs = score(model, va, vi)
    vrefs = {f"{b:.0%}": vref_for_budget(va, vi, vs, b) for b in WAKE_BUDGETS}
    vrefs["catch_all"] = vref_catch_all(va, vi, vs)      # all Vrefs come from validation only
    te = Data(a.cache, test_p)
    ti = te.grid()
    ts = score(model, te, ti)
    main = vrefs[f"{MAIN_BUDGET:.0%}"]
    res = dict(fold=k, settings=settings, val_score=best, cost=model.cost(),
               channel_strength=channel_strength(model),
               val_results={n: metrics(va, vi, vs, v) for n, v in vrefs.items()},
               test_results={n: metrics(te, ti, ts, v) for n, v in vrefs.items()},
               chips=[metrics(te, ti, score(model, te, ti, model.draw_chip()), main)
                      for _ in range(a.chips)])
    export(model, vrefs, out)
    done.write_text(json.dumps(res, indent=1))
    ckpt.unlink(missing_ok=True)
    return res


def channel_strength(model):
    l = model.levels(model.w1).detach().abs().sum(1)
    n = len(model.channels)
    return {int(c): float(l[i] + l[i + n]) for i, c in enumerate(model.channels)}


def export(model, vrefs, out):
    """Resistor list for LTspice/hardware. Positive levels go on the + column, negative on -."""
    names = [CHANNELS[c] for c in model.channels.tolist()]
    pre1 = [n + "_up" for n in names] + [n + "_down" for n in names]
    with open(out / "resistors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "from", "to", "level", "column", "ohms"])
        for layer, pre, post, L in [
                (1, pre1, [f"h{j}" for j in range(model.w1.shape[1])], model.levels(model.w1)),
                (2, [f"h{j}" for j in range(model.w1.shape[1])], ["out"], model.levels(model.w2))]:
            for i, row in enumerate(L.detach().round().int().tolist()):
                for j, l in enumerate(row):
                    if l:
                        w.writerow([layer, pre[i], post[j], l, "+" if l > 0 else "-", round(R_UNIT / abs(l))])
    (out / "circuit.json").write_text(json.dumps(dict(
        vref=vrefs, cap_F=CAP, r_leak_hidden=R_HID, r_leak_out=R_OUT, v_threshold=V_TH,
        v_spike=V_SPIKE, pulse_s=PULSE, rail_V=RAIL), indent=1))


def summarize(rs, title):
    c = rs[0]["cost"]
    print(f"\n=== {title}: {c['channels']} channels, {c['neurons']} neurons, {c['weights']} weights, "
          f"~{np.mean([r['cost']['resistors'] for r in rs]):.0f} resistors, {len(rs)} fold(s), TEST ===")
    print(f"{'Vref set for':>13} {'caught':>9} {'sens':>6} {'false wake time':>16} {'false/h':>8} "
          f"{'median delay':>13} {'<=' + str(MAX_DELAY_S) + ' s':>7}")

    def line(name, ms):
        n, t = sum(m["caught"] for m in ms), sum(m["seizures"] for m in ms)
        h, d = sum(m["hours"] for m in ms), [x for m in ms for x in m["delays"]]
        fw = sum(m["false_wake_time"] * m["hours"] for m in ms) / h
        print(f"{name:>13} {f'{n}/{t}':>9} {n / max(t, 1):6.1%} {fw:16.2%} "
              f"{sum(m['false_alarms'] for m in ms) / h:8.2f} "
              f"{(f'{np.median(d):.0f} s' if d else '-'):>13} "
              f"{sum(x <= MAX_DELAY_S for x in d) / max(t, 1):7.0%}")
    for n in rs[0]["test_results"]:
        line(n, [r["test_results"][n] for r in rs])
    if rs[0]["chips"]:
        s = [sum(r["chips"][i]["caught"] for r in rs) / max(1, sum(r["chips"][i]["seizures"] for r in rs))
             for i in range(len(rs[0]["chips"]))]
        print(f"with circuit errors at {MAIN_BUDGET:.0%}: sens {np.mean(s):.1%} mean, {min(s):.1%} worst "
              f"of {len(s)} simulated chips")


def run_config(a, folds, hidden, n_ch):
    rs = []
    for k in a.fold_list:
        ch = list(range(18))
        if n_ch < 18:   # rank channels with this fold's own 18-channel model: no test leakage
            full = train_fold(a, folds, k, hidden, ch, Path(a.out) / f"c18_h{hidden}" / f"fold{k}")
            rank = sorted(full["channel_strength"].items(), key=lambda q: -q[1])
            ch = sorted(int(c) for c, _ in rank[:n_ch])
        rs.append(train_fold(a, folds, k, hidden, ch, Path(a.out) / f"c{n_ch}_h{hidden}" / f"fold{k}"))
    summarize(rs, f"c{n_ch}_h{hidden}")
    return rs


def table(a):
    """Print every finished network and save the same numbers to summary.csv."""
    rows = []
    for d in sorted(Path(a.out).glob("c*_h*")):
        rs = [json.loads(f.read_text()) for f in sorted(d.glob("fold*/result.json"))]
        if not rs:
            continue
        summarize(rs, d.name)
        for v in rs[0]["test_results"]:
            ms = [r["test_results"][v] for r in rs]
            h, n = sum(m["hours"] for m in ms), sum(m["seizures"] for m in ms)
            c = sum(m["caught"] for m in ms)
            rows.append([d.name, len(rs), rs[0]["cost"]["weights"], v, c, n, round(c / max(n, 1), 4),
                         round(sum(m["false_wake_time"] * m["hours"] for m in ms) / h, 4),
                         round(sum(m["false_alarms"] for m in ms) / h, 3)])
    if not rows:
        raise SystemExit(f"No finished folds in {a.out} yet")
    with open(Path(a.out) / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows([["network", "folds", "weights", "vref_set_for", "caught", "seizures",
                                  "sensitivity", "false_wake_time", "false_alarms_per_h"]] + rows)
    print(f"\nSaved {Path(a.out) / 'summary.csv'}")


def smallest_ok(table, tol=0.03):
    """Smallest network whose VALIDATION score is within tol of the best."""
    top = max(v for v, _, _ in table)
    return min((w, key) for v, w, key in table if v >= top - tol)[1]


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("cmd", choices=["prep", "train", "sweep", "table"])
    p.add_argument("--data", default="chbmit")
    p.add_argument("--cache", default="cache")
    p.add_argument("--out", default="runs")
    p.add_argument("--folds", help="JSON list of patient lists, to reuse your own folds")
    p.add_argument("--fold-list", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--channels", type=int, default=18)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--neg-ratio", type=int, default=5)
    p.add_argument("--pos-weight", type=float, default=3.0)
    p.add_argument("--rate-penalty", type=float, default=0.05)
    p.add_argument("--chips", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "prep":
        return prep(a)
    if a.cmd == "table":
        return table(a)
    folds = json.loads(Path(a.folds).read_text()) if a.folds else make_folds(a.cache)
    for x, y in SAME_PERSON.items():
        if any((x in f) != (y in f) for f in folds):
            print(f"WARNING: {x} and {y} are the same person but sit in different folds")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "folds.json").write_text(json.dumps(folds))
    print("device:", "cuda" if torch.cuda.is_available() else "CPU")
    if a.cmd == "train":
        run_config(a, folds, a.hidden, a.channels)
        return
    val = lambda rs: float(np.mean([r["val_score"] for r in rs]))
    t1 = [(val(rs := run_config(a, folds, h, 18)), rs[0]["cost"]["weights"], h) for h in (32, 16, 8, 4)]
    h = smallest_ok(t1)
    t2 = [(val(rs := run_config(a, folds, h, c)), rs[0]["cost"]["weights"], c) for c in (18, 8, 4)]
    c = smallest_ok(t2)
    print(f"\nSmallest network within 0.03 of the best validation score: {c} channels, {h} neurons "
          f"-> {a.out}/c{c}_h{h}")


if __name__ == "__main__":
    main()
