"""Transfer learning (Section 3.7): what a network that starts from the IPM's efficiency network saves.

  source    a network trained on the efficiency of every IPM design outside the test set
  pf        the same motors, another quantity: the power factor
  fscw      another motor, the same quantity: the efficiency of the FSCW designs. The first layer always starts from
            random numbers, because this motor has ten dimensions instead of twelve

  scratch   every layer starts from random numbers
  naive     every layer starts from the source
  reset     the same, but the output layer starts from random numbers
  staged    first only the new layers train (pf: the output layer, fscw: the first layer) while the others are frozen,
            then all of them at a tenth of the learning rate

  map       the widest map decoder: the whole map at once
  seq       the recurrent network with attention and excitation inputs: the operating points as a sequence. The
            power-factor head starts from the source's efficiency head

A training set of n designs is the first n of a random order of the designs outside the test set, one order per draw.
The training is that of train_batches.py with two changes for small sets: below 80 designs a quarter is kept aside, at
most ten, and the waits of 40 and 120 epochs last at least 1,000 and 3,000 steps.

    python -m data_gen.ml.train_transfer <ipm dataset> <fscw dataset> <out> [--sizes 10,25] [--draws 3] [--workers 4]

Each training writes <out>/jobs/<study>_<net>_<mode>_n<designs>_d<draw>.npz and the weights beside it; finished ones are
skipped. scores.csv has one row per training: the RMSE of the median test design, its 90th percentile, all pooled.
"""
from . import train_batches as tb              # first: it sets one thread per training before numpy is loaded
import argparse
import functools
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import fscw12_config, ipm24_config

MODES, NETS = ("scratch", "naive", "reset", "staged"), {"map": "width4x", "seq": "gru_att_exc"}
FIRST = {"map": ("head.0.",), "seq": ("encoder.weight_ih_l0", "encoder.bias_ih_l0")}
QUANTITY = {"source": "eta", "pf": "pf", "fscw": "eta"}
HEAD = {"eta": (1, "efficiency_head."), "pf": (2, "power_factor_head.")}         # output and layer of the recurrent net
MIN_STEPS = 1000
_ARGS = None


def _setup(args):
    global _ARGS
    import torch
    _ARGS = args
    torch.set_num_threads(1)


def flat_speed(envelope):
    """Base speed of the FSCW motor: the last speed at which the envelope still gives its torque at standstill. Some
    of these designs are never labelled MTPA, so the regimes cannot tell it."""
    less = np.flatnonzero((envelope.T_em_Nm < 0.999 * envelope.T_em_Nm.iloc[0]).to_numpy())
    return float(envelope.N_rpm.iloc[less[0] - 1 if len(less) else -1])


@functools.lru_cache(maxsize=None)
def motor(study):
    """The data of a study's motor, its 200 test designs and the designs to draw training sets from."""
    if study == "fscw":
        D = tb.load(_ARGS.fscw, float(fscw12_config().limits.I_max_peak_A), flat_speed)
        order = np.random.default_rng(2026).permutation(len(D.X))
        D.test, reserved = np.sort(order[:200]), order[:400]          # 200 more stay reserved for choosing settings
    else:
        D = tb.load(_ARGS.ipm, float(ipm24_config().limits.I_max_peak_A))
        D.test = reserved = np.arange(*tb.TEST)
    D.pool = np.setdiff1d(np.arange(len(D.X)), reserved)
    return D


def tensors(D, net, quantity, fit_on):
    """Inputs, target and mask of every design, scaled with the fitted designs."""
    import torch
    mean, std = D.X[fit_on].mean(0), D.X[fit_on].std(0)
    X = (D.X - mean) / std
    if net == "map":
        Y = getattr(D, quantity)
        arrays = X, np.nan_to_num(Y), np.isfinite(Y)
    else:
        x, y, real = tb.sequences(D, X, excitation=True)
        arrays = x, y[:, :, HEAD[quantity][0]], real
    return [torch.as_tensor(a) for a in arrays], (mean, std)


def start(net, f, study, mode):
    """Loads the source into `f`, except the layers that start from random numbers, whose names it returns."""
    import torch
    source = torch.load(_ARGS.out / "weights" / f"source_{net}.pth", weights_only=False)["net"]
    last = ("decoder.2.",) if net == "map" else (HEAD[QUANTITY[study]][1],)
    new = (FIRST[net] if study == "fscw" else ())
    if mode == "reset" or (study, mode) == ("pf", "staged"):
        new += last
    if net == "seq" and study == "pf":                                 # the source never trained this head
        source = {k: source[k.replace(HEAD["pf"][1], HEAD["eta"][1])] for k in source}
    own = f.state_dict()
    f.load_state_dict({k: own[k] if new and k.startswith(new) else v for k, v in source.items()})
    return new


def _run(job):
    import torch
    study, net, mode, n, draw = job
    name = f"source_{net}" if study == "source" else f"{study}_{net}_{mode}_n{n:04d}_d{draw}"
    out = _ARGS.out / "jobs" / f"{name}.npz"
    if out.exists():
        return name
    t0, D = time.time(), motor(study)
    order = np.random.default_rng(100 + draw).permutation(D.pool)[:n]
    k = max(n // 8, min(10, n // 4))
    aside, fit_on = order[:k], order[k:]
    (x, y, real), scale = tensors(D, net, QUANTITY[study], fit_on)
    read = (lambda f, x: f(x)) if net == "map" else (lambda f, x: f(x)[:, :, HEAD[QUANTITY[study]][0]])
    loss = lambda f, i: ((read(f, x[i]) - y[i]) ** 2 * real[i]).sum() / real[i].sum()
    steps = max(1, round(len(fit_on) / tb.BATCH))
    settings = {"weight_decay": 1e-5 if net == "map" else 0.0, "patience": max(40, int(np.ceil(MIN_STEPS / steps))),
                "max_epochs": _ARGS.epochs, "seed": draw}
    torch.manual_seed(1000 + draw)
    f = tb.build(NETS[net], x.shape[-1])
    losses = []
    if mode != "scratch":
        new = start(net, f, study, mode)
    if mode == "staged":
        for k, p in f.named_parameters():
            p.requires_grad = k.startswith(new)
        losses.append(tb.fit(f, loss, fit_on, aside, lr=1e-3, **settings))
        for p in f.parameters():
            p.requires_grad = True
    losses.append(tb.fit(f, loss, fit_on, aside, lr=1e-4 if mode == "staged" else 1e-3, **settings))
    f.eval()
    with torch.no_grad():
        pred = torch.cat([read(f, x[i]) for i in np.array_split(D.test, 8)]).numpy()
    torch.save({"net": f.state_dict(), "scale": scale}, _ARGS.out / "weights" / f"{name}.pth")
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, pred=pred.astype(np.float32), train_loss=np.float32(sum((h for h, _ in losses), [])),
             aside_loss=np.float32(sum((h for _, h in losses), [])), seconds=time.time() - t0)
    tmp.rename(out)
    return name


def score(out):
    rows = []
    for f in sorted(p for p in (out / "jobs").glob("*_n*_d*.npz") if not p.stem.endswith(".tmp")):
        study, net, mode, n, draw = f.stem.split("_")
        D, pred = motor(study), np.load(f)["pred"].astype(float)
        if net == "map":
            true = getattr(D, QUANTITY[study])[D.test]
            real = np.isfinite(true)
        else:
            _, y, real = tb.sequences(D, D.X, excitation=True)
            true, real = y[D.test][:, :, HEAD[QUANTITY[study]][0]], real[D.test]
        e2 = np.where(real, (pred - true) ** 2, 0.0)
        axes = tuple(range(1, e2.ndim))
        per = np.sqrt(e2.sum(axes) / real.sum(axes))
        rows.append({"study": study, "net": net, "mode": mode, "n": int(n[1:]), "draw": int(draw[1:]),
                     "typical": np.median(per), "p90": np.quantile(per, 0.9), "rmse": np.sqrt(e2.sum() / real.sum())})
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("ipm", "fscw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--sizes", type=lambda s: [int(v) for v in s.split(",")],
                    default=[10, 25, 50, 100, 200, 400, 800, 1600, 2800])
    ap.add_argument("--draws", type=int, default=0, help="random orders per size; 0: five up to 200 designs, else three")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=100000, help="the most epochs of a training")
    a = ap.parse_args()
    for d in ("jobs", "weights"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    _setup(a)
    everything = len(motor("source").pool)
    first = [("source", w, "scratch", everything, 0) for w in NETS]
    then = [(s, w, m, n, d) for n in sorted(a.sizes, reverse=True) for s in ("pf", "fscw") for w in NETS
            for d in range(a.draws or (5 if n <= 200 else 3)) for m in MODES]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_setup, initargs=(a,)) as pool:
        for jobs in (first, then):                                     # every other training needs the sources
            for k, job in enumerate(as_completed([pool.submit(_run, j) for j in jobs]), 1):
                print(f"{k}/{len(jobs)} {job.result()}", flush=True)
    score(a.out)


if __name__ == "__main__":
    main()
