"""Training in small batches: the networks of Sections 3.6 to 3.9 on the designs of Section 3.3.

  envelope                     EnvelopeMLP: top speed and peak torque from the dimensions
  baseline, depth1, width2x, width4x
                               MapDecoder: the normalised efficiency map from the dimensions
  gru, gru_att, gru_att_exc    MotorPerformanceRNN of Section 3.5: torque, efficiency and power factor at the
                               operating points of a design, which are read as a sequence; without attention, with
                               attention, and with attention and the excitation inputs

One training design in eight is kept aside. The others are fitted with Adam in batches of about 32. When the loss
on the designs kept aside has not improved for 40 epochs the learning rate is halved, when it has not improved for
120 epochs the training stops, and the weights of the best epoch are kept. Inputs and targets are scaled with the
fitted designs alone. In `curve` the envelope network has shorter waits, 15 and 45 epochs, and a weight decay of 1e-4.

    python -m data_gen.ml.train_batches folds <dataset> <out>     every network on five folds of all designs
    python -m data_gen.ml.train_batches curve <dataset> <out>     100 to 2,800 designs, tested on the same 200
             [--nets a,b] [--workers 4]

<dataset> is a folder written by run_dataset.py for the 24-slot IPM motor. Each training writes <out>/jobs/<name>.npz
(predictions and losses) and <out>/weights/<name>.pth; finished ones are skipped. At the end `folds` writes
predictions.npz (every design predicted by the network that never saw it) and `curve` writes scores.csv.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")            # one thread per training, several trainings side by side
import argparse
import copy
import functools
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..config import ipm24_config
from .data import kfold_indices

GRIDS = ("baseline", "depth1", "width2x", "width4x")
SEQUENCES = {"gru": (False, False), "gru_att": (True, False), "gru_att_exc": (True, True)}  # attention, excitation
SIZES, DRAWS, TEST = (100, 200, 400, 800, 1600, 2800), 3, (600, 800)     # the learning curves
LR, BATCH, HIDDEN = 1e-3, 32, 128


# ------------------------------------------------------------------------------------------------------------ data
def base_speed(envelope):
    """The last speed at which the envelope is still flat: the speed before the first one that is not MTPA."""
    left = np.flatnonzero((envelope.regime != "MTPA").to_numpy())
    return float(envelope.N_rpm.iloc[left[0] - 1 if len(left) and left[0] else -1])


def load(dataset, i_max, flat_until=base_speed):
    """Dimensions X, maps, envelope values E and operating points P (one row per point) of a dataset folder."""
    dataset = Path(dataset)
    m, pf = np.load(dataset / "master_dataset.npz"), np.load(dataset / "master_pf_dataset.npz")
    rows = []
    for k, d in enumerate(int(i) for i in m["design_idxs"]):
        p3 = pd.read_csv(dataset / f"design_{d:03d}" / "phase3_eta_points.csv")
        env = pd.read_csv(dataset / f"design_{d:03d}" / "phase2_trajectory.csv")
        env = env[env.regime != "infeasible"]
        top = float(p3.N_rpm.max())
        t_env = np.interp(p3.N_rpm, env.N_rpm, env.T_em_Nm)
        rows.append(pd.DataFrame({
            "design": k, "eta": p3.eta, "pf": p3.pf, "T_rel": p3.T_em_Nm / float(m["T_max_Nm"][k]),
            "N_norm": p3.N_rpm / top, "T_norm": p3.T_em_Nm / t_env, "I_norm": np.hypot(p3.i_d_A, p3.i_q_A) / i_max,
            "gamma_norm": np.degrees(np.arctan2(-p3.i_d_A, p3.i_q_A)) / 90.0, "N_base_norm": flat_until(env) / top}))
    return SimpleNamespace(
        X=m["design_params"].astype(np.float32), P=pd.concat(rows, ignore_index=True),
        E=np.stack([m["N_max_rpm"], m["T_max_Nm"]], axis=1).astype(np.float32),
        eta=m["eta_norm_grids"].astype(np.float32), pf=pf["pf_norm_grids"].astype(np.float32))


def sequences(D, X, excitation):
    """Inputs (designs, steps, inputs), targets, and which steps are real: shorter sequences repeat their last point."""
    cols = ["N_norm", "T_norm"] + (["I_norm", "gamma_norm", "N_base_norm"] if excitation else [])
    points, targets = D.P[cols].to_numpy(np.float32), D.P[["T_rel", "eta", "pf"]].to_numpy(np.float32)
    counts = D.P.groupby("design").size().to_numpy()
    steps, start = np.arange(counts.max()), np.cumsum(counts) - counts
    at = start[:, None] + np.minimum(steps, counts[:, None] - 1)
    x = np.concatenate([points[at], np.repeat(X[:, None], len(steps), axis=1)], axis=2)
    return x.astype(np.float32), targets[at], steps < counts[:, None]


# -------------------------------------------------------------------------------------------------------- networks
@functools.lru_cache(maxsize=None)
def recurrent_classes():
    """MotorPerformanceRNN and MotorLoss, defined in the notebook of Section 3.5: its code cells are run once."""
    import nbformat
    ns = {}
    for c in nbformat.read(Path(__file__).resolve().parents[2] / "03_architectures.ipynb", as_version=4).cells:
        if c.cell_type == "code":
            exec(compile(c.source, "03_architectures.ipynb", "exec"), ns)
    return ns["MotorPerformanceRNN"], ns["MotorLoss"]


def build(name, n_inputs):
    from .models import MAPDECODER_PRESETS, EnvelopeMLP, MapDecoder
    if name == "envelope":
        return EnvelopeMLP(input_dim=n_inputs, hidden=(32, 32), output_dim=2)
    if name in GRIDS:
        return MapDecoder(input_dim=n_inputs, **MAPDECODER_PRESETS[name])
    return recurrent_classes()[0](input_size=n_inputs, hidden_size=HIDDEN, output_size=3, dropout=0.0,
                                  use_attention=SEQUENCES[name][0])


def fit(net, loss, fit_on, aside, lr=LR, weight_decay=0.0, patience=40, max_epochs=2000, seed=0):
    """Trains every parameter of `net` that requires a gradient; loss(net, designs) is a mean over those designs.
    Leaves the weights of the best epoch in `net` and returns the losses per epoch on both groups of designs."""
    import torch
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    plan = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=patience)
    rng = np.random.default_rng(seed)

    def step(designs):
        opt.zero_grad(set_to_none=True)
        value = loss(net, designs)
        value.backward()
        opt.step()
        return float(value.item())

    best, best_at, keep, hist, held = np.inf, 0, copy.deepcopy(net.state_dict()), [], []
    for ep in range(max_epochs):
        net.train()
        parts = np.array_split(rng.permutation(fit_on), max(1, round(len(fit_on) / BATCH)))
        hist.append(np.mean([step(p) for p in parts]))
        net.eval()
        with torch.no_grad():
            held.append(float(loss(net, aside)))
        plan.step(held[-1])
        if held[-1] < best:
            best, best_at, keep = held[-1], ep, copy.deepcopy(net.state_dict())
        elif ep - best_at >= 3 * patience:
            break
    net.load_state_dict(keep)
    return hist, held


def train(D, name, fit_on, aside, seed, **settings):
    """One training; `settings` replace those of fit(). Returns the network, its predictions as a function of the
    designs, the losses and the scaling."""
    import torch
    mean, std = D.X[fit_on].mean(0), D.X[fit_on].std(0)
    X = torch.as_tensor((D.X - mean) / std)
    torch.manual_seed(seed)
    if name == "envelope":
        e_mean, e_std = D.E[fit_on].mean(0), D.E[fit_on].std(0)
        E = torch.as_tensor((D.E - e_mean) / e_std)
        net, wd = build(name, X.shape[1]), 0.0
        loss = lambda net, i: ((net(X[i]) - E[i]) ** 2).mean()
        read = lambda i: net(X[i]).numpy() * e_std + e_mean
    elif name in GRIDS:
        Y, M = torch.as_tensor(np.nan_to_num(D.eta)), torch.as_tensor(np.isfinite(D.eta))
        net, wd = build(name, X.shape[1]), 1e-5
        loss = lambda net, i: ((net(X[i]) - Y[i]) ** 2 * M[i]).sum() / M[i].sum()
        read = lambda i: net(X[i]).numpy()
    else:
        x, y, real = (torch.as_tensor(v) for v in sequences(D, X.numpy(), SEQUENCES[name][1]))
        net, wd, weighted = build(name, x.shape[2]), 0.0, recurrent_classes()[1]()
        loss = lambda net, i: weighted(net(x[i])[real[i]][None], y[i][real[i]][None])     # real points only
        read = lambda i: net(x[i]).numpy()[real[i].numpy()]                 # one row per point, in the order of D.P

    def predict(designs, pieces=1):
        net.eval()
        with torch.no_grad():
            return np.concatenate([read(i) for i in np.array_split(designs, pieces)])

    losses = fit(net, loss, np.sort(fit_on), aside, **{"weight_decay": wd, "max_epochs": _ARGS.epochs, **settings})
    return net, predict, losses, (mean, std)


# ------------------------------------------------------------------------------------------------------------ jobs
_ARGS = SimpleNamespace(epochs=2000)


def _setup(args):
    global _ARGS
    import torch
    _ARGS = args
    torch.set_num_threads(1)


@functools.lru_cache(maxsize=None)
def _data():
    return load(_ARGS.dataset, float(ipm24_config().limits.I_max_peak_A))


def _split(job):
    """The designs a job fits, keeps aside and predicts."""
    n = len(_data().X)
    if job[0] == "folds":
        rest, held_out = kfold_indices(n, k=5, seed=0)[job[2] - 1]
        order = np.random.default_rng(100 + job[2]).permutation(rest)
        return order[len(rest) // 8:], order[:len(rest) // 8], held_out
    test = np.arange(*TEST)
    chosen = np.random.default_rng(100 + job[3]).permutation(np.setdiff1d(np.arange(n), test))[:job[2]]
    aside = chosen[:max(job[2] // 8, 10)]
    return np.setdiff1d(chosen, aside), aside, test


def _run(job):
    import torch
    name = "_".join([job[1], f"f{job[2]}" if job[0] == "folds" else f"n{job[2]:04d}_d{job[3]}"])
    out = _ARGS.out / "jobs" / f"{name}.npz"
    if not out.exists():
        t0, (fit_on, aside, predicted) = time.time(), _split(job)
        settings = {"patience": 15, "weight_decay": 1e-4} if job[:2] == ("curve", "envelope") else {}
        net, predict, (hist, held), (mean, std) = train(_data(), job[1], fit_on, aside, seed=job[-1], **settings)
        torch.save({"net": net.state_dict(), "mean": mean, "std": std}, _ARGS.out / "weights" / f"{name}.pth")
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, pred=predict(predicted, 8).astype(np.float32), designs=predicted, train_loss=np.float32(hist),
                 aside_loss=np.float32(held), seconds=time.time() - t0)
        tmp.rename(out)
    return name


def collect_folds(out):
    """predictions.npz: for every design the predictions of the network that never saw it."""
    D, keep = _data(), {}
    dsg = D.P.design.to_numpy()
    for name in ("envelope", *GRIDS, *SEQUENCES):
        for f in range(1, 6):
            z = np.load(out / "jobs" / f"{name}_f{f}.npz")
            at = np.isin(dsg, z["designs"]) if name in SEQUENCES else z["designs"]
            shape = (len(dsg) if name in SEQUENCES else len(D.X), *z["pred"].shape[1:])
            keep.setdefault(name, np.full(shape, np.nan, np.float32))[at] = z["pred"]
    np.savez_compressed(out / "predictions.npz", **keep)


def collect_curve(out):
    """scores.csv: the error of the median test design for maps and points, mean errors in % for the envelope."""
    D, rows = _data(), []
    for f in sorted((out / "jobs").glob("*_n*_d*.npz")):
        z, (name, n, draw) = np.load(f), f.stem.rsplit("_", 2)
        row, te = {"net": name, "n": int(n[1:]), "draw": int(draw[1:])}, z["designs"]
        if name == "envelope":
            top, peak = 100 * np.abs(z["pred"] / D.E[te] - 1).mean(0)
            row |= {"top_speed_pct": top, "peak_torque_pct": peak}
        elif name in GRIDS:
            row["typical"] = np.median(np.sqrt(np.nanmean((z["pred"] - D.eta[te]) ** 2, axis=(1, 2))))
        else:
            P = D.P[D.P.design.isin(te)]
            e2 = pd.Series((z["pred"][:, 1] - P.eta.to_numpy()) ** 2)
            row["typical"] = np.sqrt(e2.groupby(P.design.to_numpy()).mean()).median()
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["folds", "curve"])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--nets", type=lambda s: s.split(","))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2000, help="the most epochs of a training")
    a = ap.parse_args()
    for d in ("jobs", "weights"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    if a.study == "folds":
        jobs = [("folds", w, f) for w in a.nets or ("envelope", *GRIDS, *SEQUENCES) for f in range(1, 6)]
    else:
        jobs = [("curve", w, n, d) for n in reversed(SIZES) for w in a.nets or ("envelope", "width4x", "gru_att_exc")
                for d in range(DRAWS)]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_setup, initargs=(a,)) as pool:
        for k, job in enumerate(as_completed([pool.submit(_run, j) for j in jobs]), 1):
            print(f"{k}/{len(jobs)} {job.result()}", flush=True)
    if not a.nets:
        _setup(a)
        (collect_folds if a.study == "folds" else collect_curve)(a.out)


if __name__ == "__main__":
    main()
