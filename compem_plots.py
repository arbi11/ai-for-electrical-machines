"""Figures and tables shared by every chapter of the CompEM book.

The notebooks keep only the ML code and call these functions for plots and
result tables. Every series differs by colour, line style and marker, so the
figures stay readable when the book is printed in black and white.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, Rectangle
from cycler import cycler

# Categorical colours in fixed order: blue, orange, aqua, yellow.
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
LINESTYLES = ("-", "--", ":", "-.")
MARKERS = ("o", "s", "^", "D")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

# Magnitudes use one hue from light to dark; signed values use blue and
# orange around a neutral grey, so zero is never a colour.
SEQUENTIAL = LinearSegmentedColormap.from_list("compem_seq", ["#f4f7fb", COLORS[0], "#123a6b"])
DIVERGING = LinearSegmentedColormap.from_list("compem_div", [COLORS[0], "#f2f1ec", COLORS[1]])

# Printed figures are 90% of the text width (about 5.2 in), so this width
# keeps the fonts at their nominal size on the page.
WIDTH = 5.2

STYLE = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "figure.constrained_layout.use": True,
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.5,
    "legend.frameon": False,
    "axes.prop_cycle": cycler(color=COLORS) + cycler(linestyle=LINESTYLES),
}


def book_style():
    """Apply the book style to every figure drawn after this call."""
    plt.rcParams.update(STYLE)


def series_style(i):
    """Colour, line style and marker of the i-th series (fixed order, never cycled)."""
    if i >= len(COLORS):
        raise ValueError(f"at most {len(COLORS)} series per plot; facet or group the rest")
    return {"color": COLORS[i], "linestyle": LINESTYLES[i], "marker": MARKERS[i]}


def training_curves(history, ylabel="Loss", logy=True, title=None):
    """Plot one curve per entry of `history`, e.g. {"train": [...], "val": [...]}.

    Each curve is labelled at its last epoch with its final value.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
        for i, (name, values) in enumerate(history.items()):
            values = np.asarray(values, dtype=float)
            epochs = np.arange(1, len(values) + 1)
            step = max(1, len(values) // 8)
            ax.plot(epochs, values, label=name, markevery=(i * step // 2, step),
                    markerfacecolor="white", **series_style(i))
            ax.annotate(f"{values[-1]:.2g}", (epochs[-1], values[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.margins(x=0.08)
        if title:
            ax.set_title(title)
        ax.legend(loc="upper right")
        plt.show()


def parity(y_true, y_pred, unit="", quantity="Value", residuals=True):
    """Predicted against true values and, optionally, the residuals against true values."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    u = f" [{unit}]" if unit else ""
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    point = {"color": COLORS[0], "s": 18, "edgecolors": "white", "linewidths": 0.6}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2 if residuals else 1,
                                 figsize=(WIDTH, 2.5) if residuals else (WIDTH / 2, 2.5))
        axes = np.atleast_1d(axes)
        lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax = axes[0]
        ax.plot([lo, hi], [lo, hi], color=MUTED, linestyle="--", linewidth=1)
        ax.scatter(y_true, y_pred, **point)
        ax.set_xlabel(f"True {quantity.lower()}{u}")
        ax.set_ylabel(f"Predicted {quantity.lower()}{u}")
        ax.set_aspect("equal")
        ax.text(0.04, 0.96, f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.3g}{' ' + unit if unit else ''}",
                transform=ax.transAxes, va="top", fontsize=8)
        if residuals:
            ax = axes[1]
            ax.axhline(0, color=MUTED, linestyle="--", linewidth=1)
            ax.scatter(y_true, y_pred - y_true, **point)
            ax.set_xlabel(f"True {quantity.lower()}{u}")
            ax.set_ylabel(f"Predicted − true{u}")
        plt.show()


def metrics_table(metrics, fmt="{:#.3g}"):
    """Show results as a table: {"RMSE [N]": 1.66, ...}, or {model: {metric: value}}."""
    def show(v):
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)

    # Values are formatted before the table is built, so a column that mixes
    # counts and decimals keeps each in its own format.
    first = next(iter(metrics.values()))
    if isinstance(first, dict):
        cols = {name: [show(col[k]) for k in first] for name, col in metrics.items()}
        df = pd.DataFrame({"Metric": list(first), **cols})
    else:
        df = pd.DataFrame({"Metric": list(metrics), "Value": [show(v) for v in metrics.values()]})
    return df.style.hide(axis="index")


def activation_grid(alpha=0.1, z_max=3.0):
    """ReLU, sigmoid, tanh and leaky ReLU (left) with their derivatives (right)."""
    z = np.linspace(-z_max, z_max, 601)
    sig = 1 / (1 + np.exp(-z))
    acts = {
        "ReLU": (np.maximum(0, z), (z > 0).astype(float)),
        "Sigmoid": (sig, sig * (1 - sig)),
        "Tanh": (np.tanh(z), 1 - np.tanh(z) ** 2),
        f"Leaky ReLU (α = {alpha:g})": (np.where(z > 0, z, alpha * z), np.where(z > 0, 1.0, alpha)),
    }
    with plt.rc_context(STYLE):
        fig, (ax_f, ax_d) = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharex=True)
        for i, (name, (f, df)) in enumerate(acts.items()):
            style = series_style(i)
            ax_f.plot(z, f, label=name, markevery=(30 + 15 * i, 120), markerfacecolor="white", **style)
            ax_d.plot(z, df, markevery=(30 + 15 * i, 120), markerfacecolor="white", **style)
        ax_f.set_ylim(-1.2, z_max)
        ax_d.set_ylim(-0.1, 1.15)
        ax_f.set(xlabel="$z$", ylabel="$f(z)$")
        ax_d.set(xlabel="$z$", ylabel="$f'(z)$")
        fig.legend(loc="outside upper center", ncols=4, handlelength=2.5)
        plt.show()


def c_core_sketch(core_width=190.0, gap=10.0):
    """The C-core geometry built by FEMMSolver.analyze_c_core_armature, in mm.

    Steel and copper are drawn with hatching; the 1,000 mm air box is not shown.
    """
    w, g = core_width, gap
    steel = {"facecolor": "#e4e3de", "edgecolor": INK, "hatch": "////", "linewidth": 0.8}
    copper = {"facecolor": "white", "edgecolor": INK, "hatch": "xxx", "linewidth": 0.8}
    parts = [
        ((0, 0), 50, 200, steel),           # back iron
        ((50, 150), w - 50, 50, steel),     # top arm
        ((50, 0), w - 50, 50, steel),       # bottom arm
        ((w + g, 0), 50, 200, steel),       # armature
        ((-20, 80), 20, 40, copper),        # coil side, +N turns
        ((50, 80), 20, 40, copper),         # coil side, -N turns
    ]
    with plt.rc_context({**STYLE, "axes.grid": False, "hatch.linewidth": 0.4}):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
        for xy, dx, dy, props in parts:
            ax.add_patch(Rectangle(xy, dx, dy, **props))
        # flux path through the core, both gaps and the armature
        path = np.array([[25, 25], [25, 175], [w + g + 25, 175], [w + g + 25, 25], [25, 25]])
        ax.plot(path[:, 0], path[:, 1], color=COLORS[0], linestyle="--", linewidth=1.2)
        ax.annotate("", xy=(w * 0.55, 175), xytext=(w * 0.45, 175),
                    arrowprops={"arrowstyle": "-|>", "color": COLORS[0], "linewidth": 1.2})
        label = {"fontsize": 8, "ha": "center", "va": "center",
                 "bbox": {"facecolor": "white", "edgecolor": "none", "pad": 1}}
        ax.text(25, 100, "back iron", rotation=90, **label)
        ax.text((50 + w) / 2, 25, "steel arm", **label)
        ax.text(w + g + 25, 100, "armature", rotation=90, **label)
        ax.text(-10, 135, "$+N$", **label)
        ax.text(60, 135, "$-N$", **label)
        ax.text((50 + w) / 2, 100, "air", color=MUTED, fontsize=8, ha="center", va="center")
        dim = {"arrowstyle": "<->", "color": INK, "linewidth": 0.8, "shrinkA": 0, "shrinkB": 0}
        ax.annotate("", xy=(0, -18), xytext=(w, -18), arrowprops=dim)
        ax.text(w / 2, -28, "core width $w$", fontsize=8, ha="center", va="top")
        ax.annotate("", xy=(w, 215), xytext=(w + g, 215), arrowprops=dim)
        ax.text(w + g / 2, 222, "gap $g$", fontsize=8, ha="center", va="bottom")
        ax.annotate("$F$", xy=(w + g + 52, 100), xytext=(w + g + 100, 100), fontsize=9,
                    va="center", arrowprops={"arrowstyle": "-|>", "color": COLORS[1], "linewidth": 2})
        ax.set_xlim(-40, w + g + 110)
        ax.set_ylim(-50, 240)
        ax.set_aspect("equal")
        ax.axis("off")
        plt.show()


def _cell_values(ax, values, im, fmt="{:.2f}"):
    """Write each value in its cell, in white on dark cells and ink on light ones."""
    for (r, c), v in np.ndenumerate(values):
        rgb = to_rgb(im.cmap(im.norm(v)))
        dark = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.5
        ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7,
                color="white" if dark else INK)


def _pixel_axes(ax, title):
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def conv_demo(seed=42):
    """One 3x3 convolution worked through on a 5x5 input (top), and where the
    taps of a standard and a dilated 3x3 kernel land on a 7x7 input (bottom)."""
    rng = np.random.default_rng(seed)
    x = rng.random((5, 5))
    x[1:4, 1:4] += 0.6
    k = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float) / 4.0
    y = np.array([[np.sum(x[i:i + 3, j:j + 3] * k) for j in range(3)] for i in range(3)])
    box = {"fill": False, "edgecolor": COLORS[1], "linewidth": 2}
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig = plt.figure(figsize=(WIDTH, 3.9))
        top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05])
        ax_x, ax_k, ax_y = top.subplots(1, 3)
        lim = np.abs(y).max()
        im = ax_x.imshow(x, cmap=SEQUENTIAL, vmin=0, vmax=x.max())
        _cell_values(ax_x, x, im)
        ax_x.add_patch(Rectangle((-0.5, -0.5), 3, 3, **box))
        _pixel_axes(ax_x, "Input (5 × 5)")
        im = ax_k.imshow(k, cmap=DIVERGING, vmin=-0.5, vmax=0.5)
        _cell_values(ax_k, k, im)
        _pixel_axes(ax_k, "Kernel (3 × 3)")
        im = ax_y.imshow(y, cmap=DIVERGING, vmin=-lim, vmax=lim)
        _cell_values(ax_y, y, im)
        ax_y.add_patch(Rectangle((-0.5, -0.5), 1, 1, **box))
        _pixel_axes(ax_y, "Output (3 × 3)")
        for ax, step, title in zip(bottom.subplots(1, 2), (1, 2),
                                   ("Standard 3 × 3: covers 3 × 3", "Dilation 2: covers 5 × 5")):
            ax.imshow(np.zeros((7, 7)), cmap="Greys", vmin=0, vmax=1)
            ax.set_xticks(np.arange(-0.5, 7), minor=True)
            ax.set_yticks(np.arange(-0.5, 7), minor=True)
            ax.grid(which="minor", color=GRID, linewidth=0.8)
            taps = 3 + step * np.array([-1, 0, 1])
            for r in taps:
                for c in taps:
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=COLORS[0],
                                           edgecolor="white", linewidth=1))
            span = 2 * step + 1
            ax.add_patch(Rectangle((3 - step - 0.5, 3 - step - 0.5), span, span,
                                   fill=False, edgecolor=COLORS[1], linewidth=1.5, linestyle="--"))
            _pixel_axes(ax, title)
            ax.tick_params(which="minor", length=0)
        plt.show()


def unet_diagram(dilations=(1, 2, 1, 2), base=32, size=256):
    """The UNetField encoder-decoder: one box per convolution block, labelled with
    its channels and side length in pixels. Hatched blocks use the dilation given."""
    enc = [(base, size, 1)] + [(base * m, size >> (i + 1), d)
                               for i, (m, d) in enumerate(zip((2, 4, 8, 8), dilations))]
    dec = [(base * 4, size >> 3), (base * 2, size >> 2), (base, size >> 1), (base, size)]
    w, h = 0.78, 0.62
    with plt.rc_context({**STYLE, "axes.grid": False, "hatch.linewidth": 0.4}):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.7))

        def block(x, y, ch, px, dil=1, face="white"):
            ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=face, edgecolor=INK,
                                   linewidth=0.8, hatch="////" if dil > 1 else None))
            ax.text(x, y, f"{ch} ch\n{px} px", ha="center", va="center", fontsize=7,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})

        def arrow(p, q, color, style="-|>", ls="-"):
            ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, color=color,
                                         linewidth=1.1, linestyle=ls, shrinkA=0, shrinkB=0))

        for i, (ch, px, d) in enumerate(enc):
            block(i, -i, ch, px, d, "#e4e3de")
            if i:
                arrow((i - 1 + 0.15, -(i - 1) - h / 2), (i - 0.15, -i + h / 2), COLORS[1])
        for j, (ch, px) in enumerate(dec):
            x, y = 5 + j, -3 + j
            block(x, y, ch, px)
            arrow((x - 1 + 0.15, y - 1 + h / 2), (x - 0.15, y - h / 2), COLORS[0], ls="--")
            arrow((3 - j + w / 2, y), (x - w / 2, y), MUTED, ls=":")
        arrow((-1.05, 0), (-w / 2, 0), INK)
        ax.text(-1.1, 0.42, "mask +\nexcitation", fontsize=7, ha="left", va="bottom")
        arrow((8 + w / 2, 0), (9.0, 0), INK)
        ax.text(9.05, 0.42, "$|B| / B_{max}$", fontsize=7, ha="right", va="bottom")
        handles = [plt.Line2D([], [], color=COLORS[1], label="2 × 2 max-pool"),
                   plt.Line2D([], [], color=COLORS[0], linestyle="--", label="bilinear 2× up"),
                   plt.Line2D([], [], color=MUTED, linestyle=":", label="skip (concatenate)"),
                   Rectangle((0, 0), 1, 1, facecolor="#e4e3de", edgecolor=INK, hatch="////",
                             linewidth=0.8, label="dilation 2 (dilated U-Net)")]
        ax.legend(handles=handles, loc="lower right", fontsize=7, handlelength=2.2)
        ax.set_xlim(-1.2, 9.1)
        ax.set_ylim(-4.45, 0.95)
        ax.set_aspect("equal")
        ax.axis("off")
        plt.show()


def _mean_std(draws):
    draws = np.asarray(draws, dtype=float)
    return draws.mean(axis=0).ravel(), draws.std(axis=0).ravel()


def interval_plot(draws, y_true, unit="", quantity="Value", level=0.90):
    """One panel per method: the mean prediction with its central interval
    (mean +/- z sigma) against the true value, samples sorted by true value.

    draws: {method: array (n_draws, n_samples[, 1])} of predictions per draw."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    order = np.argsort(y_true)
    rank = np.arange(1, len(y_true) + 1)
    z = NormalDist().inv_cdf(0.5 + level / 2)
    u = f" [{unit}]" if unit else ""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(draws), figsize=(WIDTH, 2.5), sharey=True)
        for i, (ax, (name, d)) in enumerate(zip(np.atleast_1d(axes), draws.items())):
            mean, std = _mean_std(d)
            style = series_style(i)
            ax.errorbar(rank, mean[order], yerr=z * std[order], fmt=style["marker"],
                        color=style["color"], markersize=3, elinewidth=0.8, capsize=0,
                        label=f"prediction, {level:.0%} interval")
            ax.plot(rank, y_true[order], linestyle="none", marker="o", markersize=4,
                    markerfacecolor="none", markeredgecolor=INK, markeredgewidth=0.7, label="FEMM")
            ax.set_title(name)
            ax.set_xlabel("Test sample, sorted by FEMM value")
        np.atleast_1d(axes)[0].set_ylabel(f"{quantity}{u}")
        np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=7)
        plt.show()


def uncertainty_diagnostics(draws, y_true, unit=""):
    """Left: fraction of samples inside the central interval against the nominal
    level (on the diagonal = calibrated, above = intervals too wide). Right: the
    absolute error against the predicted standard deviation."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    levels = np.linspace(0.05, 0.95, 19)
    u = f" [{unit}]" if unit else ""
    with plt.rc_context(STYLE):
        fig, (ax_c, ax_e) = plt.subplots(1, 2, figsize=(WIDTH, 2.5))
        ax_c.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
        top = 0.0
        for i, (name, d) in enumerate(draws.items()):
            mean, std = _mean_std(d)
            err = np.abs(y_true - mean)
            z = np.array([NormalDist().inv_cdf(0.5 + p / 2) for p in levels])
            observed = [(err < k * std).mean() for k in z]
            style = series_style(i)
            ax_c.plot(levels, observed, markevery=3, markerfacecolor="white", label=name, **style)
            ax_e.scatter(std, err, s=14, marker=style["marker"], facecolors="none",
                         edgecolors=style["color"], linewidths=0.8, label=name)
            top = max(top, std.max(), err.max())
        ax_c.set(xlabel="Nominal interval level", ylabel="Observed coverage",
                 xlim=(0, 1), ylim=(0, 1.02))
        ax_c.set_aspect("equal")
        ax_c.legend(loc="lower right", fontsize=7)
        ax_e.plot([0, top], [0, top], color=MUTED, linestyle="--", linewidth=1)
        ax_e.set(xlabel=f"Predicted standard deviation{u}", ylabel=f"Absolute error{u}")
        plt.show()


def field_maps(maps, titles, label="", unit="", extent=None, window=None, error=True,
               points=None):
    """Field maps side by side on one shared colour scale, the first one being the
    reference (e.g. FEMM, then a prediction). With error=True a last panel shows
    |maps[-1] - maps[0]| on its own scale.

    extent: (xmin, xmax, ymin, ymax) of the arrays in mm (pixels if None);
    window: (xmin, xmax, ymin, ymax) to show, in the same units;
    points: (N, 2) positions, such as observation points, marked on the field panels."""
    maps = [np.asarray(m, dtype=float) for m in maps]
    panels = maps + ([np.abs(maps[-1] - maps[0])] if error else [])
    names = list(titles) + (["Absolute error"] if error else [])
    if maps[0].min() < 0:
        lim = max(np.abs(m).max() for m in maps)
        scale = {"cmap": DIVERGING, "vmin": -lim, "vmax": lim}
    else:
        scale = {"cmap": SEQUENTIAL, "vmin": 0, "vmax": max(m.max() for m in maps)}
    u = f" [{unit}]" if unit else ""
    axis = "mm" if extent is not None else "px"
    with plt.rc_context({**STYLE, "axes.grid": False}):
        n = len(panels)
        width = WIDTH if n > 1 else WIDTH / 2
        fig, axes = plt.subplots(1, n, figsize=(width, width / n + 1.0),
                                 sharex=True, sharey=True, squeeze=False)
        axes = axes[0]
        for i, (ax, m, name) in enumerate(zip(axes, panels, names)):
            is_err = error and i == n - 1
            im = ax.imshow(m, origin="lower", extent=extent, interpolation="nearest",
                           **({"cmap": SEQUENTIAL, "vmin": 0} if is_err else scale))
            if points is not None and not is_err:
                ax.scatter(points[:, 0], points[:, 1], s=6, marker="o", facecolors="white",
                           edgecolors=INK, linewidths=0.5)
            ax.set_title(name)
            ax.set_xlabel(f"$x$ [{axis}]")
            if window is not None:
                ax.set_xlim(window[0], window[1])
                ax.set_ylim(window[2], window[3])
            if i == 0:
                ax.set_ylabel(f"$y$ [{axis}]")
            if is_err:
                fig.colorbar(im, ax=ax, location="bottom", label=f"Error{u}")
            elif i == len(maps) - 1:
                fig.colorbar(im, ax=list(axes[:len(maps)]), location="bottom",
                             shrink=0.6, label=f"{label}{u}")
        plt.show()


def profile(x, curves, xlabel="", ylabel="", logx=False, vlines=None):
    """Line cuts through fields, e.g. |B| along a radius: one curve per entry of
    `curves` ({name: values}), the first drawn as the reference. vlines marks
    positions such as a wire radius: {label: x}."""
    x = np.asarray(x, dtype=float)
    step = max(1, len(x) // 10)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
        for i, (name, y) in enumerate(curves.items()):
            ax.plot(x, np.asarray(y, dtype=float), label=name, markevery=(i * step // 3, step),
                    markerfacecolor="white", **series_style(i))
        for label, xv in (vlines or {}).items():
            ax.axvline(xv, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
            ax.annotate(label, (xv, 1), xycoords=("data", "axes fraction"), xytext=(3, -3),
                        textcoords="offset points", fontsize=7, va="top", color=MUTED)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right")
        plt.show()


# ---------------------------------------------------------------------------
# Added for Chapter 3 (2026-10-26). Generic: map grids, error-bar curves, bar
# comparisons, paired comparisons, distributions and uncertainty checks.
# ---------------------------------------------------------------------------

HATCHES = ("", "////", "xxx", "...")


def map_grid(maps, col_titles=None, row_labels=None, extent=None, xlabel="",
             ylabel="", limits=None, diverging=None, cbar_labels=None,
             panel_titles=None):
    """A grid of 2-D maps, maps[row][col]: for example one row per design
    and one column per quantity (truth, prediction, error). NaN cells, such
    as points outside an operating envelope, are left blank.

    limits[c]: (vmin, vmax) of column c. A column with both bounds given
    shares one colour bar under it; a None bound takes the panel's own range
    and gives the panel its own colour bar. diverging[c]: True draws column c
    on the blue-orange scale, symmetric about zero. panel_titles[r][c]
    replaces col_titles on single panels."""
    maps = [[np.asarray(m, dtype=float) for m in row] for row in maps]
    nrows, ncols = len(maps), len(maps[0])
    limits = list(limits) if limits is not None else [None] * ncols
    diverging = list(diverging) if diverging is not None else [False] * ncols
    cbar_labels = list(cbar_labels) if cbar_labels is not None else [""] * ncols
    shared = [lim is not None and None not in lim for lim in limits]
    panel_h = min(0.62 * WIDTH / ncols, 1.1)
    height = (nrows * (panel_h + 0.3) + (0.8 if not all(shared) else 0.25)
              + (0.6 if any(shared) else 0) + (0.2 if panel_titles is not None else 0))
    bar = 0.32 / height          # colour-bar height as a fraction of the figure
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=True,
                                 figsize=(WIDTH, height))
        for c in range(ncols):
            ims = []
            for r in range(nrows):
                ax, m = axes[r, c], maps[r][c]
                lo, hi = limits[c] if limits[c] is not None else (None, None)
                if diverging[c]:
                    top = hi if hi is not None else np.nanmax(np.abs(m))
                    scale = {"cmap": DIVERGING, "vmin": -top, "vmax": top}
                else:
                    scale = {"cmap": SEQUENTIAL,
                             "vmin": np.nanmin(m) if lo is None else lo,
                             "vmax": np.nanmax(m) if hi is None else hi}
                im = ax.imshow(np.ma.masked_invalid(m), origin="lower", aspect="auto",
                               extent=extent, interpolation="nearest", **scale)
                ims.append(im)
                title = None
                if panel_titles is not None:
                    title = panel_titles[r][c]
                elif r == 0 and col_titles is not None:
                    title = col_titles[c]
                if title:
                    ax.set_title(title)
                if r == nrows - 1:
                    ax.set_xlabel(xlabel)
                if c == 0:
                    label = ylabel
                    if row_labels is not None:
                        label = f"{row_labels[r]}\n{ylabel}" if ylabel else row_labels[r]
                    ax.set_ylabel(label)
                if not shared[c]:
                    fig.colorbar(im, ax=ax, location="bottom", shrink=0.9,
                                 fraction=bar * nrows, label=cbar_labels[c])
            if shared[c]:
                fig.colorbar(ims[-1], ax=list(axes[:, c]), location="bottom", shrink=0.9,
                             fraction=bar, pad=0.6 * bar, aspect=12, label=cbar_labels[c])
        plt.show()


def errorbar_curves(x, curves, xlabel="", ylabel="", logx=False, band=False,
                    bars=None, bars_title=None, ylim=None):
    """Mean plus or minus one standard deviation against x, one series per
    entry of curves ({name: (mean, std)}), as error bars or, with
    band=True, as shaded bands. bars ({name: (mean, std)}) adds a panel on
    the right with the same series as bars, e.g. their values at one x."""
    x = np.asarray(x, dtype=float)
    with plt.rc_context(STYLE):
        if bars is None:
            fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
        else:
            fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6),
                                           width_ratios=[1.7, 1])
        for i, (name, (mean, std)) in enumerate(curves.items()):
            mean = np.asarray(mean, dtype=float)
            std = np.nan_to_num(np.asarray(std, dtype=float))
            style = series_style(i)
            if band:
                ax.plot(x, mean, label=name, markerfacecolor="white", **style)
                ax.fill_between(x, mean - std, mean + std, color=style["color"],
                                alpha=0.15, linewidth=0)
            else:
                ax.errorbar(x, mean, yerr=std, label=name, capsize=2.5,
                            markerfacecolor="white", elinewidth=0.8, **style)
        if logx:
            ax.set_xscale("log")
            ax.minorticks_off()
        if len(x) <= 10:
            ax.set_xticks(x)
            ax.set_xticklabels([f"{v:g}" for v in x])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(loc="lower right")
        if bars is not None:
            pos = np.arange(len(bars))
            for i, (name, (mean, std)) in enumerate(bars.items()):
                color = series_style(i)["color"]
                ax_b.bar(pos[i], mean, yerr=std, capsize=3, color=color, alpha=0.85,
                         hatch=HATCHES[i], edgecolor=INK, linewidth=0.6,
                         error_kw={"elinewidth": 0.8, "ecolor": INK})
            ax_b.axhline(0, color=MUTED, linewidth=0.8)
            ax_b.set_xticks(pos)
            ax_b.set_xticklabels(list(bars), rotation=20, ha="right")
            ax_b.set_ylabel(ylabel)
            if bars_title:
                ax_b.set_title(bars_title)
        plt.show()


def error_vs_designs(panels, xlabel="Training designs"):
    """Error against the number of training designs on logarithmic axes, one panel per entry of
    panels: {title, ylabel, curves: {name: (designs, mean, standard deviation)}} and, if the free
    corner is not found by itself, legend (a location)."""
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, len(panels), figsize=(WIDTH, 2.6), squeeze=False)
        for ax, p in zip(axs[0], panels):
            sizes, values = set(), []
            for i, (name, (n, mean, sd)) in enumerate(p["curves"].items()):
                n, mean, sd = np.asarray(n, float), np.asarray(mean, float), np.nan_to_num(np.asarray(sd, float))
                ax.errorbar(n, mean, yerr=np.minimum(sd, 0.9 * mean), label=name, capsize=2, markerfacecolor="white",
                            elinewidth=0.8, **{**series_style(i), "markersize": 4})
                sizes |= set(n)
                values += [*mean, *((mean + sd) / 1.2)]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.minorticks_off()
            sizes = sorted(sizes)
            shown, span = [sizes[-1]], np.log(sizes[-1] / sizes[0])
            for v in sizes[-2::-1]:                 # leave out a label that would touch its right neighbour
                if np.log(shown[-1] / v) > 0.11 * span:
                    shown.append(v)
            ax.set_xticks(sizes, [f"{v:,.0f}" if v in shown else "" for v in sizes], fontsize=6.5)
            lo, hi = min(values) / 1.35, max(values) * 1.35
            ticks = [d * 10.0 ** e for e in range(-5, 3) for d in (1, 2, 5) if lo <= d * 10.0 ** e <= hi]
            ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
            ax.set_ylim(lo, hi)
            ax.set_title(p["title"])
            ax.set_xlabel(xlabel)
            ax.set_ylabel(p["ylabel"])
            ax.legend(loc=p.get("legend", "best"), fontsize=6.5)
        plt.show()


def bar_comparison(values, ylabel="", errors=None, labels=None, ylim=None):
    """One bar per entry of values ({name: value}), with optional error bars
    ({name: error}) and a text label above each bar ({name: text})."""
    names = list(values)
    if len(names) > len(COLORS):
        raise ValueError(f"at most {len(COLORS)} bars; group the rest")
    pos = np.arange(len(names))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
        for i, name in enumerate(names):
            err = None if errors is None else errors[name]
            ax.bar(pos[i], values[name], yerr=err, capsize=4, width=0.6,
                   color=COLORS[i], alpha=0.85, hatch=HATCHES[i], edgecolor=INK,
                   linewidth=0.6, error_kw={"elinewidth": 0.8, "ecolor": INK})
            if labels is not None:
                top = values[name] + (err or 0)
                ax.annotate(labels[name], (pos[i], top), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=7.5, color=INK)
        ax.set_xticks(pos)
        ax.set_xticklabels(names)
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(axis="x", visible=False)
        plt.show()


def paired_comparison(a, b, a_label, b_label, unit="", titles=None, labels=None,
                      max_xticks=None, headroom=None):
    """Per-item values of two methods (for example the error of each design).
    Left: b against a with the line b = a and the number of items on each
    side of it. Right: a histogram of a - b with its mean and median.
    Optional: titles (left, right); labels (x, y, histogram x) in place of the
    method names; max_xticks caps the histogram's x tick labels; headroom
    raises the histogram's top to that multiple of its tallest bar, so the
    mean and median label clears the bars."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    u = f" [{unit}]" if unit else ""
    delta = a - b
    with plt.rc_context(STYLE):
        fig, (ax_s, ax_h) = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
        top = max(np.nanmax(a), np.nanmax(b)) * 1.05
        ax_s.plot([0, top], [0, top], color=MUTED, linestyle="--", linewidth=1)
        ax_s.scatter(a, b, s=6, color=COLORS[0], alpha=0.35, linewidths=0)
        x_lab, y_lab, d_lab = labels if labels else (
            f"{a_label}{u}", f"{b_label}{u}", f"{a_label} − {b_label}{u}")
        ax_s.set(xlim=(0, top), ylim=(0, top), xlabel=x_lab, ylabel=y_lab)
        ax_s.set_aspect("equal")
        ax_s.text(0.04, 0.96, f"{b_label} lower: {int((b < a).sum())}\n"
                              f"{a_label} lower: {int((b > a).sum())}",
                  transform=ax_s.transAxes, va="top", fontsize=7.5)
        counts, _, _ = ax_h.hist(delta[np.isfinite(delta)], bins=40, color=COLORS[0],
                                 alpha=0.8, edgecolor="white", linewidth=0.4)
        ax_h.axvline(0, color=INK, linewidth=0.8)
        ax_h.set(xlabel=d_lab, ylabel="Count")
        if max_xticks:
            ax_h.xaxis.set_major_locator(plt.MaxNLocator(max_xticks))
        if headroom:
            ax_h.set_ylim(0, counts.max() * headroom)
        if titles:
            ax_s.set_title(titles[0])
            ax_h.set_title(titles[1])
        ax_h.text(0.97, 0.96, f"mean {np.nanmean(delta):+.4f}\n"
                              f"median {np.nanmedian(delta):+.4f}",
                  transform=ax_h.transAxes, va="top", ha="right", fontsize=7.5)
        plt.show()


def distribution(values, xlabel="", against=None, against_label="", bins=40):
    """Histogram of per-item values with the median marked; with `against`,
    a second panel plots the values against another per-item quantity."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    med = float(np.median(finite))
    with plt.rc_context(STYLE):
        if against is None:
            fig, ax_h = plt.subplots(figsize=(WIDTH, 2.4))
        else:
            fig, (ax_h, ax_s) = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
        ax_h.hist(finite, bins=bins, color=COLORS[0], alpha=0.8, edgecolor="white",
                  linewidth=0.4)
        ax_h.axvline(med, color=COLORS[1], linestyle="--", linewidth=1.2,
                     label=f"median {med:.3f}")
        ax_h.set(xlabel=xlabel, ylabel="Count")
        ax_h.legend(loc="upper right")
        if against is not None:
            ax_s.scatter(against, values, s=6, color=COLORS[0], alpha=0.35,
                         linewidths=0)
            ax_s.set(xlabel=against_label, ylabel=xlabel)
        plt.show()


def calibration_panels(sigma, residual, group_sigma=None, sample=None, n_bins=10):
    """Four checks of predicted standard deviations against residuals
    (true minus predicted), both flat arrays over the same points: |residual|
    against sigma (only the indices in `sample`, if given); the mean
    |residual| in n_bins quantile bins of sigma; the observed share of points
    within k sigma against the Gaussian level for k = 0.25 to 3; and a
    histogram of group_sigma, e.g. the mean sigma of each design."""
    sigma = np.asarray(sigma, dtype=float)
    err = np.abs(np.asarray(residual, dtype=float))
    idx = np.arange(sigma.size) if sample is None else np.asarray(sample)
    edges = np.quantile(sigma, np.linspace(0, 1, n_bins + 1))
    which = np.clip(np.digitize(sigma, edges[1:-1]), 0, n_bins - 1)
    bin_sigma = np.array([sigma[which == k].mean() for k in range(n_bins)])
    bin_err = np.array([err[which == k].mean() for k in range(n_bins)])
    ks = np.linspace(0.25, 3.0, 12)
    nominal = np.array([2 * NormalDist().cdf(k) - 1 for k in ks])
    observed = np.array([(err <= k * sigma).mean() for k in ks])
    diag = {"color": MUTED, "linestyle": "--", "linewidth": 1}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.8))
        ax = axes[0, 0]
        top = max(sigma[idx].max(), err[idx].max()) * 1.05
        ax.scatter(sigma[idx], err[idx], s=2, color=COLORS[0], alpha=0.2, linewidths=0)
        ax.plot([0, top], [0, top], **diag)
        ax.set(xlim=(0, top), ylim=(0, top), xlabel="Predicted σ",
               ylabel="|Residual|", title="Each point")
        ax = axes[0, 1]
        top = max(bin_sigma.max(), bin_err.max()) * 1.05
        ax.plot(bin_sigma, bin_err, markerfacecolor="white", **series_style(0))
        ax.plot([0, top], [0, top], **diag)
        ax.set(xlim=(0, top), ylim=(0, top), xlabel="Mean predicted σ in bin",
               ylabel="Mean |residual| in bin", title=f"{n_bins} quantile bins of σ")
        ax = axes[1, 0]
        ax.plot(nominal, observed, markerfacecolor="white", **series_style(0))
        ax.plot([0, 1], [0, 1], **diag)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Gaussian level of ±kσ",
               ylabel="Observed share within ±kσ", title="Coverage")
        ax.set_aspect("equal")
        ax = axes[1, 1]
        if group_sigma is not None:
            g = np.asarray(group_sigma, dtype=float)
            g = g[np.isfinite(g)]
            ax.hist(g, bins=40, color=COLORS[0], alpha=0.8, edgecolor="white",
                    linewidth=0.4)
            med = float(np.median(g))
            ax.axvline(med, color=COLORS[1], linestyle="--", linewidth=1.2,
                       label=f"median {med:.4f}")
            ax.legend(loc="upper right")
            ax.set(xlabel="Mean predicted σ per group", ylabel="Count",
                   title="Sharpness")
        else:
            ax.axis("off")
        plt.show()


def uncertainty_scatter(y_true, mean, sigma, unit="", quantity="Value"):
    """Left: the mean prediction with plus or minus one sigma against the true
    value. Right: the absolute error against sigma, with |error| = sigma."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    mean = np.asarray(mean, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float).ravel()
    err = np.abs(mean - y_true)
    u = f" [{unit}]" if unit else ""
    diag = {"color": MUTED, "linestyle": "--", "linewidth": 1}
    with plt.rc_context(STYLE):
        fig, (ax_p, ax_e) = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
        top = max(y_true.max(), mean.max()) * 1.05
        ax_p.errorbar(y_true, mean, yerr=sigma, fmt="o", markersize=2,
                      color=COLORS[0], alpha=0.4, ecolor=MUTED, elinewidth=0.5)
        ax_p.plot([0, top], [0, top], **diag)
        ax_p.set(xlim=(0, top), ylim=(0, top), xlabel=f"True {quantity.lower()}{u}",
                 ylabel=f"Predicted {quantity.lower()} ± σ{u}")
        ax_p.set_aspect("equal")
        top = max(sigma.max(), err.max()) * 1.05
        ax_e.scatter(sigma, err, s=6, color=COLORS[0], alpha=0.4, linewidths=0)
        ax_e.plot([0, top], [0, top], **diag)
        ax_e.set(xlim=(0, top), ylim=(0, top), xlabel=f"Predicted σ{u}",
                 ylabel=f"Absolute error{u}")
        plt.show()


# ---------------------------------------------------------------------------
# Chapters 4 and 5: stored outputs, multi-panel result figures, small helpers
# ---------------------------------------------------------------------------

def _cell_outputs(notebook, cell):
    import json
    with open(notebook, encoding="utf-8") as f:
        return json.load(f)["cells"][cell].get("outputs", [])


def stored_text(notebook, cell):
    """The text a code cell of a stored, executed notebook printed (its stream outputs)."""
    def text(o):
        t = o.get("text", "")
        return "".join(t) if isinstance(t, list) else t
    return "".join(text(o) for o in _cell_outputs(notebook, cell) if o.get("output_type") == "stream")


def stored_figure(notebook, cell, index=0):
    """Show, unchanged, the index-th image that a code cell of a stored executed
    notebook produced: for figures whose data were never saved, so the run that
    made them cannot be repeated without training again."""
    import base64
    from IPython.display import Image, display
    pngs = [o["data"]["image/png"] for o in _cell_outputs(notebook, cell)
            if "image/png" in o.get("data", {})]
    data = pngs[index]
    display(Image(data=base64.b64decode("".join(data) if isinstance(data, list) else data),
                  format="png"))


# Material and region colours of the C-core and SynRM design grids. Iron is
# near-black and air near-white, so a topology reads the same in grey scale.
IRON, AIR = "#2b2b2b", "#f7f5ee"


def _series(panel):
    x = panel.get("x")
    out = []
    for name, v in panel.get("series", {}).items():
        xs, ys = (v if isinstance(v, tuple) else (x, v))
        ys = np.asarray(ys, dtype=float)
        xs = np.arange(1, len(ys) + 1) if xs is None else np.asarray(xs, dtype=float)
        out.append((name, xs, ys))
    if len(out) > len(COLORS):
        raise ValueError(f"at most {len(COLORS)} series per panel; split the panel")
    return out


def _symlog(ax, linthresh, axis_values):
    """Symmetric-log y axis with at most five labelled decades (zero included)."""
    ax.set_yscale("symlog", linthresh=linthresh)
    top = np.nanmax(np.concatenate([np.ravel(v) for v in axis_values]))
    lo, hi = int(np.floor(np.log10(linthresh))), int(np.ceil(np.log10(max(top, linthresh))))
    step = max(1, -(-(hi - lo) // 4))
    ax.set_yticks([0] + [10.0 ** k for k in range(lo, hi + 1, step)])
    ax.set_ylim(bottom=0)


def _lines(ax, p):
    series = _series(p)
    for i, (name, xs, ys) in enumerate(series):
        style = series_style(i)
        if not p.get("markers", len(xs) <= 60):
            style = {**style, "marker": None}
        ax.plot(xs, ys, label=name, markerfacecolor="white", markevery=max(1, len(xs) // 12),
                linewidth=p.get("widths", {}).get(name, 1.5), **style)
    if "band" in p:
        lo, hi = (np.asarray(v, dtype=float) for v in p["band"])
        xs = series[0][1] if series else np.arange(1, len(lo) + 1)
        ax.fill_between(xs, lo, hi, color=COLORS[0], alpha=0.15, linewidth=0,
                        label=p.get("band_label"))
    for k, (y, label) in enumerate(p.get("hlines", [])):
        ax.axhline(y, color=MUTED if k == 0 else INK, linestyle=":" if k == 0 else "-.",
                   linewidth=1.1, label=label)
    if "vline" in p:
        xv, label = p["vline"]
        ax.axvline(xv, color=MUTED, linestyle="--", linewidth=0.9)
        ax.annotate(label, (xv, 1), xycoords=("data", "axes fraction"), xytext=(3, -3),
                    textcoords="offset points", va="top", fontsize=7.5, color=INK)
    if p.get("logy"):
        ax.set_yscale("log")
    if p.get("symlog"):
        _symlog(ax, p["symlog"], [ys for _, _, ys in series])
    if "ylim" in p:
        ax.set_ylim(*p["ylim"])
    if "right" in p:
        ax_r = ax.twinx()
        for name, v in p["right"].items():
            xs, ys = (v if isinstance(v, tuple) else (series[0][1] if series else None, v))
            ys = np.asarray(ys, dtype=float)
            xs = np.arange(1, len(ys) + 1) if xs is None else xs
            ax_r.plot(xs, ys, color=MUTED, linestyle="--", linewidth=1.1, label=name)
        ax_r.set_ylabel(p.get("right_label", ""), color=MUTED)
        ax_r.tick_params(axis="y", colors=MUTED)
        ax_r.grid(False)
        ax_r.spines["right"].set_visible(True)
        if "right_ylim" in p:
            ax_r.set_ylim(*p["right_ylim"])
        if p.get("right_symlog"):
            _symlog(ax_r, p["right_symlog"], [v[1] if isinstance(v, tuple) else v for v in p["right"].values()])
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc=p.get("legend", "best"), fontsize=7)
    elif ax.get_legend_handles_labels()[0]:
        if p.get("legend") == "below":
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5)
        else:
            ax.legend(loc=p.get("legend", "best"), fontsize=7)


def _bars(ax, p):
    groups = list(p["groups"])
    series = list(p["series"].items())
    pos = np.arange(len(groups))
    w = 0.8 / len(series)
    for i, (name, vals) in enumerate(series):
        vals = np.asarray(vals, dtype=float)
        colors = p.get("colors") or [COLORS[i]] * len(vals)
        bars = ax.bar(pos + (i - (len(series) - 1) / 2) * w, vals, width=w, color=colors,
                      alpha=0.85, hatch=HATCHES[i], edgecolor=INK, linewidth=0.6,
                      label=name if len(series) > 1 else None)
        if p.get("values", True):
            for b, v in zip(bars, vals):
                ax.annotate(p.get("fmt", "{:.2f}").format(v), (b.get_x() + b.get_width() / 2, v),
                            xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(pos)
    ax.set_xticklabels(groups, rotation=p.get("rotation", 0),
                       ha="right" if p.get("rotation") else "center")
    ax.grid(axis="x", visible=False)
    if len(series) > 1:
        ax.legend(fontsize=7)


def _hist(ax, p):
    for i, (name, vals) in enumerate(p["series"].items()):
        ax.hist(np.asarray(vals, dtype=float), bins=p.get("bins", 12), alpha=0.6,
                color=COLORS[i], hatch=HATCHES[i], edgecolor="white", linewidth=0.4, label=name)
    for k, (xv, label) in enumerate(p.get("vlines", [])):
        ax.axvline(xv, color=INK if k == 0 else MUTED, linestyle=LINESTYLES[k + 1], linewidth=1.1,
                   label=label)
    ax.set_ylabel(p.get("ylabel", "Count"))
    ax.legend(fontsize=6.5, loc=p.get("legend", "best"))


def _violin(ax, p):
    parts = ax.violinplot([np.asarray(d, dtype=float) for d in p["data"]], showmeans=True,
                          showextrema=True)
    for body in parts["bodies"]:
        body.set_facecolor(COLORS[0])
        body.set_edgecolor(INK)
        body.set_alpha(0.35)
    for key in ("cmeans", "cmins", "cmaxes", "cbars"):
        if key in parts:
            parts[key].set_color(INK)
            parts[key].set_linewidth(0.8)
    ax.set_xticks(np.arange(1, len(p["groups"]) + 1))
    ax.set_xticklabels(p["groups"])
    ax.grid(axis="x", visible=False)


def _map(ax, p):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    grid = np.asarray(p["grid"])
    cats = p["categories"]
    ax.imshow(grid, cmap=ListedColormap([c[1] for c in cats]), vmin=-0.5,
              vmax=len(cats) - 0.5, origin="upper", aspect="equal", interpolation="nearest")
    from matplotlib.collections import PatchCollection
    for k, c in enumerate(cats):
        if len(c) > 2 and c[2]:
            cells = [Rectangle((j - 0.5, i - 0.5), 1, 1) for i, j in zip(*np.nonzero(grid == k))]
            ax.add_collection(PatchCollection(cells, facecolor="none", edgecolor=INK,
                                              linewidth=0, hatch=c[2]))
    for r, c, label in p.get("points", []):
        ax.plot(c, r, marker="x", color=COLORS[1], markersize=7, markeredgewidth=2,
                linestyle="none", label=label)
    for k, (r0, c0, h, w, label) in enumerate(p.get("boxes", [])):
        ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), w, h, fill=False, label=label,
                               edgecolor=(INK, COLORS[1])[k % 2], linestyle=("--", "-")[k % 2],
                               linewidth=1.3))
    ax.grid(False)
    used = sorted(set(np.unique(grid)) | set(p.get("always", [])))
    handles = [Patch(facecolor=cats[k][1], edgecolor=MUTED, linewidth=0.5,
                     hatch=cats[k][2] if len(cats[k]) > 2 else None, label=cats[k][0])
               for k in used if cats[k][0]]
    ax.legend(handles=handles + ax.get_legend_handles_labels()[0], fontsize=6.5,
              loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax.set_xlabel(p.get("xlabel", "column"))
    ax.set_ylabel(p.get("ylabel", "row"))


def _heatmap(ax, fig, p):
    v = np.asarray(p["values"], dtype=float)
    if p.get("diverging", True):
        top = np.nanmax(np.abs(v))
        scale = {"cmap": DIVERGING, "vmin": -top, "vmax": top}
    else:
        scale = {"cmap": SEQUENTIAL}
    im = ax.imshow(np.ma.masked_invalid(v), interpolation="nearest", aspect="equal", **scale)
    if "points" in p:
        rows, cols = np.asarray(p["points"]).T
        ax.scatter(cols, rows, s=8, marker="s", facecolors="none", edgecolors=INK,
                   linewidths=0.5, label=p.get("points_label"))
        ax.legend(fontsize=7, loc="lower right")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label=p.get("cbar_label", ""))
    ax.set_xlabel(p.get("xlabel", "column"))
    ax.set_ylabel(p.get("ylabel", "row"))


def _polar(ax, p):
    from matplotlib.patches import Patch
    mask = np.asarray(p["mask"])
    nr, nc = mask.shape
    r_in, r_out, sector = p["r_in"], p["r_out"], p.get("sector", 90.0)
    dr, dt = (r_out - r_in) / nr, sector / nc
    ax.set_theta_zero_location("E")
    ax.set_thetamin(0)
    ax.set_thetamax(sector)
    ax.set_ylim(0, r_out * 1.1)
    for i in range(nr):
        for j in range(nc):
            t = np.radians(np.linspace(j * dt, (j + 1) * dt, 16))
            r1, r2 = r_in + i * dr, r_in + (i + 1) * dr
            ax.fill(np.concatenate([t, t[::-1]]), np.concatenate([np.full(16, r1), np.full(16, r2)]),
                    color=IRON if mask[i, j] else AIR, edgecolor=MUTED, linewidth=0.4)
    if "axis" in p:
        deg, label = p["axis"]
        ax.plot([np.radians(deg)] * 2, [0, r_out * 1.05], color=COLORS[1], linestyle="--",
                linewidth=1.0, label=label)
    ax.set_yticks([r_in, r_out])
    ax.set_yticklabels([f"{r_in:g}", f"{r_out:g}"], fontsize=6.5)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.legend(handles=[Patch(facecolor=IRON, label="Iron"),
                       Patch(facecolor=AIR, edgecolor=MUTED, label="Air")]
              + ax.get_legend_handles_labels()[0],
              fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3)


def panel_grid(panels, ncols=None, height=2.3, widths=None):
    """One figure of several panels, one dict per panel, drawn in the book style,
    ncols per row (span=True: the panel takes a whole row).

    Every panel takes title, xlabel and ylabel. kind selects what it draws:
      "lines" (default): x and series {name: y} or {name: (x, y)}, at most four;
          band (lo, hi) shades a range, hlines [(y, label)] adds reference lines,
          vline (x, label) marks one x, right {name: y} plots on a second axis
          (right_label, right_ylim, right_symlog), logy, symlog (linear threshold),
          ylim, markers, legend (a location, or "below" the axes);
      "bars": groups and series {name: values}, one group of bars per label
          (values=False hides the numbers, colors gives one colour per bar);
      "hist": series {name: values}, bins, vlines [(x, label)];
      "violin": groups and data, one distribution per group;
      "map": grid of integer categories with categories [(label, colour[, hatch])],
          points [(row, col, label)] and boxes [(row, col, height, width, label)];
      "heatmap": values (NaN cells blank) on the signed scale, points [(row, col)];
      "polar": mask (rows x sectors, 1 = iron), r_in, r_out, sector in degrees and
          axis (degrees, label) for a reference line;
      "image": path of a PNG file, shown as it is.
    """
    ncols = ncols or min(len(panels), 2)
    places, row, col = [], 0, 0          # a panel with span=True fills a row of its own
    for p in panels:
        if p.get("span") and col:
            row, col = row + 1, 0
        places.append((row, slice(None) if p.get("span") else col))
        col = ncols if p.get("span") else col + 1
        if col >= ncols:
            row, col = row + 1, 0
    nrows = row + (col > 0)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, height * nrows))
        gs = fig.add_gridspec(nrows, ncols, width_ratios=widths)
        for p, (r, c) in zip(panels, places):
            kind = p.get("kind", "lines")
            ax = fig.add_subplot(gs[r, c], projection="polar" if kind == "polar" else None)
            if kind == "lines":
                _lines(ax, p)
            elif kind == "bars":
                _bars(ax, p)
            elif kind == "hist":
                _hist(ax, p)
            elif kind == "violin":
                _violin(ax, p)
            elif kind == "map":
                _map(ax, p)
            elif kind == "heatmap":
                _heatmap(ax, fig, p)
            elif kind == "polar":
                _polar(ax, p)
            elif kind == "image":
                ax.imshow(plt.imread(p["path"]))
                ax.axis("off")
            if p.get("title"):
                import textwrap
                frac = (1.0 if p.get("span") else
                        (widths[c] / sum(widths) if widths else 1.0 / ncols))
                width = max(24, int(15 * WIDTH * frac))
                title = "\n".join(textwrap.fill(t, width) for t in p["title"].split("\n"))
                ax.set_title(title, pad=8 if kind == "polar" else None,
                             fontsize=7.5 if kind == "image" else None)
            if kind not in ("image", "polar", "map", "heatmap"):
                if p.get("xlabel"):
                    ax.set_xlabel(p["xlabel"])
                if p.get("ylabel") and kind != "hist":
                    ax.set_ylabel(p["ylabel"])
        plt.show()


def timeline(events, xlabel="Year"):
    """Milestones as labelled points along a time axis: events = [(year, label), ...]."""
    years = [e[0] for e in events]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 0.42 * len(events) + 0.8))
        ax.scatter(years, range(len(events)), color=COLORS[0], s=28, zorder=3)
        for i, (year, label) in enumerate(events):
            ax.annotate(f"{label} ({year})", (year, i), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(min(years) - 1, max(years) + 0.35 * (max(years) - min(years)) + 2)
        ax.set_ylim(-0.6, len(events) - 0.4)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        plt.show()


def activation_curves(functions, z_max=3.0):
    """Activation functions (left) and their numerical derivatives (right):
    functions = {name: f}, at most four, each mapping a NumPy array to an array."""
    z = np.linspace(-z_max, z_max, 1000)
    with plt.rc_context(STYLE):
        fig, (ax_f, ax_d) = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharex=True)
        for i, (name, f) in enumerate(functions.items()):
            style = series_style(i)
            y = f(z)
            ax_f.plot(z, y, label=name, markevery=(40 + 20 * i, 160), markerfacecolor="white", **style)
            ax_d.plot(z, np.gradient(y, z[1] - z[0]), markevery=(40 + 20 * i, 160),
                      markerfacecolor="white", **style)
        ax_f.set(xlabel="Input", ylabel="Output")
        ax_d.set(xlabel="Input", ylabel="Gradient")
        fig.legend(loc="outside upper center", ncols=len(functions), handlelength=2.5)
        plt.show()


# ---------------------------------------------------------------------------
# Chapter 3, Section 3.2: permanent-magnet motor theory (added 2026-11-02).
# A to D and F are drawings that carry no numbers; E, G, H and I take the
# reference design's stored values and fitted flux maps as arguments.
# The circuit drawings need schemdraw.
# ---------------------------------------------------------------------------

from matplotlib.patches import Arc, Circle, Polygon, Wedge  # noqa: E402

_STEEL = {"facecolor": "#e4e3de", "edgecolor": INK, "hatch": "////", "linewidth": 0.8}
_COPPER = {"facecolor": "white", "edgecolor": INK, "hatch": "xxx", "linewidth": 0.8}
_MAGNET = {"facecolor": "#f6bba4", "edgecolor": "none"}      # the orange at 45%, opaque
_REGIME = {"MTPA": "MTPA", "FW": "flux weakening", "MTPV": "MTPV"}


def _arrow(ax, start, end, color=INK, lw=1.0, ms=8, **kw):
    ax.add_patch(FancyArrowPatch(tuple(start), tuple(end), arrowstyle="-|>", mutation_scale=ms,
                                 color=color, linewidth=lw, shrinkA=0, shrinkB=0, **kw))


def _polar_xy(radius, degrees):
    t = np.radians(degrees)
    return np.stack([radius * np.cos(t), radius * np.sin(t)], axis=-1)


def _closed_path(waypoints, n=50, window=35):
    """A closed line through polar way points (radius, degrees), straight in (r, theta)
    between them, so a constant radius gives an arc; a circular moving average rounds the corners."""
    pts = list(waypoints) + [waypoints[0]]
    t = np.linspace(0, 1, n, endpoint=False)
    line = np.vstack([_polar_xy(r0 + (r1 - r0) * t, a0 + (a1 - a0) * t)
                      for (r0, a0), (r1, a1) in zip(pts[:-1], pts[1:])])
    k = np.ones(window) / window
    line = np.column_stack([np.convolve(np.concatenate([line[-window:, j], line[:, j], line[:window, j]]),
                                        k, "same")[window:-window] for j in (0, 1)])
    return np.vstack([line, line[:1]])


def _pocket_outline(g, p, side):
    """Outline of the air pocket on one side (side = +1 or -1) of a pole, in the pole's frame.
    p: the pole's corner points from data_gen.geometry_ipm24.pole_local."""
    def angle(q):
        return np.degrees(np.arctan2(q[1], q[0]))

    tip = [_polar_xy(g.R_rotor_outer - g.bridge, t) for t in np.linspace(angle(p["EA"]), angle(p["EB"]), 12)]
    return np.array([p["M1"], p["PA"], *tip, p["PB"], p["M2"]]) * [1, side]


def _slots(ax, g, turn=0.0):
    """The slots of the 24-slot stator, opening included."""
    from data_gen.geometry_ipm24 import slot_local       # Chapter 3's data code, so imported only here
    s, mirror = slot_local(g), np.array([1.0, -1.0])
    a = np.degrees(np.arctan2(s["bottom"][1], s["bottom"][0]))
    side = [s["bore"], s["neck"], s["top"], s["bottom"]]
    bottom = [_polar_xy(g.R_slot_bottom, t) for t in np.linspace(a, -a, 9)]
    outline = np.array(side + bottom + [q * mirror for q in side[::-1]])
    for k in range(g.num_slots):
        ax.add_patch(Polygon(_rotate(outline, turn + 360.0 / g.num_slots * k), closed=True, facecolor="white",
                             edgecolor=MUTED, linewidth=0.4, zorder=1))


def _rotor(ax, g):
    """The flat-magnet rotor of `g` in its stator, drawn with a north pole's d-axis at 0 degrees."""
    from data_gen.geometry_ipm24 import pole_local
    ax.add_patch(Wedge((0, 0), g.R_stator_outer, 0, 360, width=g.R_stator_outer - g.R_stator_bore,
                       facecolor="#f1f0ec", edgecolor=MUTED, linewidth=0.6))
    _slots(ax, g, turn=-g.rotor_offset_deg)
    ax.add_patch(Wedge((0, 0), g.R_rotor_outer, 0, 360, width=g.R_rotor_outer - g.R_rotor_inner, **_STEEL))
    ax.add_patch(Circle((0, 0), g.R_rotor_inner, facecolor="white", edgecolor=INK, linewidth=0.6))
    p = pole_local(g)
    r_mag = g.R_rotor_outer - g.magnet_inset - g.magnet_thickness / 2
    for k in range(4):
        a, sgn = 90.0 * k, 1 if k % 2 == 0 else -1          # north poles point outwards
        for side in (1, -1):
            ax.add_patch(Polygon(_rotate(_pocket_outline(g, p, side), a), closed=True, facecolor="white",
                                 edgecolor=INK, linewidth=0.5, zorder=2))
        ax.add_patch(Polygon(_rotate(p["magnet"], a), closed=True, zorder=2.1, **_MAGNET))
        er, et = _polar_xy(1.0, a), _polar_xy(1.0, a + 90)
        for x in (-0.55, 0.55):
            c = r_mag * er + x * g.magnet_half_width * et
            _arrow(ax, c - 4.5 * sgn * er, c + 4.5 * sgn * er, lw=1.0, ms=6, zorder=4)
        ax.text(*_polar_xy(0.83 * g.R_rotor_outer, a - 13), "N" if sgn > 0 else "S", fontsize=7.5, ha="center",
                va="center", fontweight="bold", zorder=4)


def _frame(ax, g, lim):
    ax.set_xlim(-lim * g.R_stator_outer, lim * g.R_stator_outer)
    ax.set_ylim(-lim * g.R_stator_outer, lim * g.R_stator_outer)
    ax.set_aspect("equal")
    ax.axis("off")


def magnetic_circuit():
    """A coil on an iron core with an air gap (left) and its magnetic circuit (right)."""
    import schemdraw
    import schemdraw.elements as elm
    with plt.rc_context({**STYLE, "axes.grid": False, "hatch.linewidth": 0.4}):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.2), width_ratios=[1.2, 1])
        for xy, dx, dy in (((0, 0), 20, 80), ((20, 60), 60, 20), ((20, 0), 60, 20),
                           ((80, 0), 20, 36), ((80, 44), 20, 36)):
            ax.add_patch(Rectangle(xy, dx, dy, **_STEEL))
        for x0 in (-9, 20):                                   # the coil on the left limb
            ax.add_patch(Rectangle((x0, 24), 9, 32, **_COPPER))
        path = np.array([[10, 10], [10, 70], [90, 70], [90, 10], [10, 10]])
        ax.plot(path[:, 0], path[:, 1], color=COLORS[0], linestyle="--", linewidth=1.2)
        _arrow(ax, (45, 70), (56, 70), color=COLORS[0], lw=1.2)
        ax.text(50, 83, r"flux $\Phi$", color=COLORS[0], fontsize=7.5, ha="center", va="bottom")
        ax.text(-1, 62, r"$N$ turns", fontsize=7.5, ha="right", va="bottom")
        _arrow(ax, (-22, 32), (-10, 32), color=COLORS[1], lw=1.2)
        ax.text(-24, 32, r"$i$", color=COLORS[1], fontsize=8.5, ha="right", va="center")
        ax.text(50, -3, "iron core", color=MUTED, fontsize=7.5, ha="center", va="top")
        ax.annotate("air gap", xy=(101, 40), xytext=(110, 40), fontsize=7.5, va="center",
                    arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.6})
        ax.set_xlim(-32, 140)
        ax.set_ylim(-12, 92)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("coil on an iron core with an air gap", fontsize=8)
        d = schemdraw.Drawing(canvas=bx, show=False)
        d.config(fontsize=8, lw=1.0, color=INK)
        src = d.add(elm.SourceV().up().label(r"MMF $N\,i$", loc="top", ofst=0.15))
        d.add(elm.Resistor().right().label(r"$\mathcal{R}_{Fe}$"))
        d.add(elm.Resistor().down().label(r"$\mathcal{R}_{g}$", loc="bottom"))
        d.add(elm.Line().left().to(src.start))
        d.add(elm.LoopCurrent([d.elements[1], d.elements[2], d.elements[3], src], direction="cw",
                              color=COLORS[0]).label(r"$\Phi$", color=COLORS[0]))
        d.draw(show=False)
        bx.set_title("its magnetic circuit", fontsize=8)
        bx.set_aspect("equal")
        bx.margins(0.14)
        bx.axis("off")
        fig.align_titles()
        plt.show()


def rotating_field(instants=(0.0, 60.0, 120.0)):
    """Three phase currents 120 degrees apart (left) and, at three instants, the MMF of each
    phase along its own axis (thin arrows) with their sum (thick grey arrow)."""
    wt = np.linspace(0, 360, 361)
    shift = {"A": 0.0, "B": -120.0, "C": 120.0}
    axis = {"A": 0.0, "B": 120.0, "C": 240.0}
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 2.3))
        gs = fig.add_gridspec(1, 4, width_ratios=[1.5, 1, 1, 1])
        ax = fig.add_subplot(gs[0])
        for k, (name, off) in enumerate(shift.items()):
            st = series_style(k)
            ax.plot(wt, np.cos(np.radians(wt + off)), color=st["color"], linestyle=st["linestyle"],
                    label=f"$i_{name.lower()}$")
        for k, t0 in enumerate(instants):
            ax.axvline(t0, color=MUTED, linewidth=0.7, linestyle=":")
            ax.text(t0 + 4, -1.32, f"({k + 1})", fontsize=6.5, color=MUTED, ha="left", va="bottom")
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlim(-5, 365)
        ax.set_ylim(-1.35, 1.35)
        ax.set_xlabel(r"$\omega_e t$ (degrees)", fontsize=8)
        ax.set_ylabel(r"current / $\hat{I}$", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(loc="upper center", ncols=3, fontsize=7, bbox_to_anchor=(0.5, 1.22), handlelength=1.8,
                  columnspacing=1.0)
        for k, t0 in enumerate(instants):
            bx = fig.add_subplot(gs[k + 1])
            parts = {n: np.cos(np.radians(t0 + shift[n])) * _polar_xy(1.0, axis[n]) for n in shift}
            _arrow(bx, (0, 0), sum(parts.values()), lw=3.0, ms=11, alpha=0.3, zorder=1)
            for j, n in enumerate(shift):
                e = _polar_xy(1.0, axis[n])
                bx.plot([-1.3 * e[0], 1.3 * e[0]], [-1.3 * e[1], 1.3 * e[1]], color=MUTED, linewidth=0.5,
                        linestyle=":")
                bx.text(*(1.7 * e), n, fontsize=6.5, color=MUTED, ha="center", va="center")
                if np.hypot(*parts[n]) > 1e-9:
                    _arrow(bx, (0, 0), parts[n], color=COLORS[j], lw=1.2, ms=6, zorder=3)
            bx.set_xlim(-1.9, 1.9)
            bx.set_ylim(-1.9, 1.9)
            bx.set_aspect("equal")
            bx.axis("off")
            bx.set_title(f"({k + 1})  {t0:.0f}°", fontsize=7.5)
        plt.show()


def dq_axes(geometry, beta=120.0):
    """Left: the four-pole rotor at theta_e = 0 with the axis of phase A and the d- and q-axes.
    Right: a current arrow of length I at the angle beta, split into i_d and i_q.
    `geometry` is an IPM24Geometry of data_gen/config.py."""
    g = geometry
    RS = g.R_stator_outer
    with plt.rc_context({**STYLE, "axes.grid": False, "hatch.linewidth": 0.4}):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), width_ratios=[1.1, 1])
        _rotor(ax, g)
        ax.plot([0, 1.12 * RS], [0, 0], color=COLORS[2], linestyle="-", linewidth=1.2)
        ax.text(1.14 * RS, 3, "d", color=COLORS[2], fontsize=8.5, ha="left", va="bottom")
        q_end = _polar_xy(1.12 * RS, 45.0)
        ax.plot([0, q_end[0]], [0, q_end[1]], color=COLORS[2], linewidth=1.2, linestyle="--")
        ax.text(*_polar_xy(1.2 * RS, 45.0), "q", color=COLORS[2], fontsize=8.5, ha="center", va="center")
        _arrow(ax, (RS + 3, -8), (RS + 26, -8), color=COLORS[3], lw=1.8, ms=9)
        ax.text(RS + 3, -14, "axis of\nphase A", fontsize=6.5, ha="left", va="top", linespacing=1.0)
        ax.add_patch(Arc((0, 0), 1.72 * RS, 1.72 * RS, theta1=0, theta2=45, color=INK, linewidth=0.7))
        ax.text(*_polar_xy(1.04 * RS, 24), "90° el.\n= 45° mech.", fontsize=6, ha="left", va="center",
                linespacing=1.0)
        _arrow(ax, _polar_xy(RS + 6, 100), _polar_xy(RS + 6, 125), color=MUTED, lw=0.8, ms=7,
               connectionstyle="arc3,rad=0.15")
        ax.text(*_polar_xy(RS + 13, 112), "rotation", fontsize=6, color=MUTED, ha="center", va="center",
                rotation=22)
        _frame(ax, g, 1.32)
        ax.set_title(r"four-pole rotor at $\theta_e = 0$", fontsize=8)
        ib = _polar_xy(1.0, beta)
        for a, lab in ((0, "$d$"), (90, "$q$")):
            e = _polar_xy(1.0, a)
            _arrow(bx, -1.15 * e * (a == 0), 1.25 * e, color=COLORS[2], ms=7)
            bx.text(*(1.33 * e), lab, color=COLORS[2], fontsize=8.5, ha="center", va="center")
        _arrow(bx, (0, 0), ib, color=COLORS[1], lw=2.0, ms=10)
        bx.plot([ib[0], ib[0]], [0, ib[1]], color=MUTED, linewidth=0.7, linestyle=":")
        bx.plot([0, ib[0]], [ib[1], ib[1]], color=MUTED, linewidth=0.7, linestyle=":")
        bx.text(ib[0] / 2, -0.08, r"$i_d = \hat{I}\cos\beta$", fontsize=7, ha="center", va="top")
        bx.text(0.04, ib[1] / 2, r"$i_q = \hat{I}\sin\beta$", fontsize=7, ha="left", va="center")
        bx.text(*(0.62 * ib + np.array([-0.12, 0.04])), r"$\hat{I}$", fontsize=8.5, color=COLORS[1],
                ha="center", va="center")
        bx.add_patch(Arc((0, 0), 0.5, 0.5, theta1=0, theta2=beta, color=INK, linewidth=0.7))
        bx.text(*_polar_xy(0.37, 28), r"$\beta$", fontsize=8.5, ha="center", va="center")
        bx.set_xlim(-1.3, 1.45)
        bx.set_ylim(-0.35, 1.45)
        bx.set_aspect("equal")
        bx.axis("off")
        bx.set_title("the current as an arrow in the rotor frame", fontsize=8)
        fig.align_titles()
        plt.show()


def flux_paths(geometry):
    """d-axis flux (left), which has to cross two magnets, and q-axis flux (right), which passes
    between and round the magnets in iron alone. `geometry` as for dq_axes."""
    g = geometry
    RO, RS = g.R_rotor_outer, g.R_stator_outer
    r_mag = RO - g.magnet_inset - g.magnet_thickness / 2
    r_yoke = RS - g.back_iron / 2
    r_core = (r_mag - g.magnet_thickness / 2 + g.R_rotor_inner) / 2
    with plt.rc_context({**STYLE, "axes.grid": False, "hatch.linewidth": 0.4}):
        fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
        for ax, kind in zip(axs, ("d", "q")):
            _rotor(ax, g)
            loops = []
            if kind == "d":     # stator, magnet of a north pole, rotor core, magnet of a south pole, stator
                for sgn in (1, -1):
                    wpts = [(r_yoke, 2), (RO, 3), (r_mag, 5), (r_core, 25), (r_core, 45), (r_core, 65), (r_mag, 85),
                            (RO, 87), (r_yoke, 88), (r_yoke, 60), (r_yoke, 30)]
                    loops.append(_closed_path([(r, sgn * a) for r, a in wpts]))
                ax.plot([0, 1.1 * RS], [0, 0], color=COLORS[2], linestyle="-", linewidth=0.8, zorder=2)
                ax.text(1.13 * RS, 3, "d", color=COLORS[2], fontsize=8.5, ha="left", va="bottom")
                title, marks = "d-axis flux crosses the magnets", (0.05, 0.62)
            else:               # in between two magnets, below or above the magnet of a pole, out between two others
                for c in (0.0, 90.0, 180.0, 270.0):
                    sgn = 1 if c in (0.0, 180.0) else -1
                    for wpts in ([(r_yoke, 43), (RO, 45), (r_mag + 4, 45), (r_core + 1, 25), (r_core + 1, 0),
                                  (r_core + 1, -25), (r_mag + 4, -45), (RO, -45), (r_yoke, -43), (r_yoke, 0)],
                                 [(r_yoke - 7, 27), (RO - 1, 27), (RO - 8, 14), (RO - 10, 0), (RO - 8, -14),
                                  (RO - 1, -27), (r_yoke - 7, -27), (r_yoke - 7, 0)]):
                        loops.append(_closed_path([(r, c + sgn * a) for r, a in wpts]))
                qe = _polar_xy(1.1 * RS, 45.0)
                ax.plot([0, qe[0]], [0, qe[1]], color=COLORS[2], linewidth=0.8, linestyle="--", zorder=2)
                ax.text(*_polar_xy(1.17 * RS, 45.0), "q", color=COLORS[2], fontsize=8.5, ha="center", va="center")
                title, marks = "q-axis flux passes round the magnets", (0.07, 0.35)
            for line in loops:
                ax.plot(line[:, 0], line[:, 1], color=COLORS[0], linewidth=1.1, linestyle="-", zorder=3)
                for f in marks:
                    k = int(f * (len(line) - 2))
                    _arrow(ax, line[k], line[k + 1], color=COLORS[0], ms=7)
            _frame(ax, g, 1.22)
            ax.set_title(title, fontsize=8)
        plt.show()


def torque_curves(lambda_pm, L_d, L_q, pole_pairs, i_max, step=5.0):
    """Curves of constant torque T = 1.5 p (lambda_PM i_q + (L_d - L_q) i_d i_q) over i_d and i_q
    for the linear model: magnet torque alone (left) and with the reluctance torque (right), with
    the current limit and its point of highest torque. The curves are drawn every `step` N m and
    carry no values."""
    p = pole_pairs
    i_d, i_q = np.meshgrid(np.linspace(-1.1 * i_max, 0.3 * i_max, 281), np.linspace(0, 1.1 * i_max, 221))
    t_mag = 1.5 * p * lambda_pm * i_q
    t_rel = 1.5 * p * (lambda_pm + (L_d - L_q) * i_d) * i_q
    beta = np.radians(np.linspace(90, 180, 9001))
    t_circ = 1.5 * p * i_max * np.sin(beta) * (lambda_pm + (L_d - L_q) * i_max * np.cos(beta))
    k = int(np.argmax(t_circ))
    best = (i_max * np.cos(beta[k]), i_max * np.sin(beta[k]))
    levels = np.arange(step, 1.5 * p * lambda_pm * i_max, step)
    th = np.linspace(0, np.pi, 400)
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.75), sharey=True)
        for ax, tg, title, pt, t_pt in ((axs[0], t_mag, r"magnet torque alone ($L_d = L_q$)", (0.0, i_max),
                                         1.5 * p * lambda_pm * i_max),
                                        (axs[1], t_rel, "with the reluctance torque", best, t_circ[k])):
            ax.contour(i_d, i_q, tg, levels=levels, colors=[MUTED], linewidths=0.6)
            ax.contour(i_d, i_q, tg, levels=[t_pt], colors=[COLORS[1]], linewidths=1.2)
            ax.plot(i_max * np.cos(th), i_max * np.sin(th), color=INK, linestyle="-", linewidth=1.2)
            ax.plot(*pt, "o", color=COLORS[1], markersize=5, markeredgecolor="white", zorder=4)
            ax.axvline(0, color=MUTED, linewidth=0.6)
            ax.set_xlim(-1.1 * i_max, 0.3 * i_max)
            ax.set_ylim(0, 1.15 * i_max)
            ax.set_aspect("equal")
            ax.set_xlabel(r"$i_d$ (A)")
            ax.set_title(title, fontsize=8)
        axs[0].set_ylabel(r"$i_q$ (A)")
        axs[0].plot([], [], color=INK, linestyle="-", linewidth=1.2, label=f"current of {i_max:g} A")
        axs[0].plot([], [], color=MUTED, linestyle="-", linewidth=0.6, label=f"constant torque, every {step:g} N m")
        axs[0].plot([], [], color=COLORS[1], linestyle="-", linewidth=1.2, marker="o", markeredgecolor="white",
                    label=f"highest torque at {i_max:g} A")
        fig.legend(loc="outside lower center", ncols=3, fontsize=7, handlelength=1.8, columnspacing=1.2)
        plt.show()


def drive_circuit():
    """Battery, DC link, the inverter's three legs of two switches, and the three motor windings."""
    import schemdraw
    import schemdraw.elements as elm
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
        d = schemdraw.Drawing(canvas=ax, show=False)
        d.config(fontsize=7.5, lw=0.9, color=INK)
        y_top, y_bot, legs = 3.0, 0.0, (4.0, 6.2, 8.4)
        d.add(elm.Battery().at((0, y_bot)).up().to((0, y_top)).label("battery", loc="top", ofst=0.25))
        d.add(elm.Line().at((0, y_top)).right().to((legs[-1], y_top)))
        d.add(elm.Line().at((0, y_bot)).right().to((legs[-1], y_bot)))
        d.add(elm.Capacitor().at((1.8, y_top)).down().to((1.8, y_bot))
              .label("DC link\n$V_{DC}$", loc="bottom", ofst=0.25))
        d.add(elm.Dot().at((1.8, y_top)))
        d.add(elm.Dot().at((1.8, y_bot)))
        y_w0, y_w1 = -1.2, -3.0
        for k, x in enumerate(legs):
            mid = (x, (y_top + y_bot) / 2)
            if k < 2:
                d.add(elm.Dot().at((x, y_top)))
                d.add(elm.Dot().at((x, y_bot)))
            d.add(elm.Switch().at((x, y_top)).down().to(mid))
            d.add(elm.Switch().at(mid).down().to((x, y_bot)))
            d.add(elm.Dot().at(mid))
            xo = x + 0.8
            d.add(elm.Line().at(mid).right().to((xo, mid[1])))
            d.add(elm.Line().at((xo, mid[1])).down().to((xo, y_w0)))     # passes the lower rail unjoined
            d.add(elm.Inductor2(loops=2).at((xo, y_w0)).down().to((xo, y_w1))
                  .label("ABC"[k], loc="bottom", ofst=0.15))
        d.add(elm.Line().at((legs[0] + 0.8, y_w1)).right().to((legs[-1] + 0.8, y_w1)))
        d.add(elm.Dot().at((legs[1] + 0.8, y_w1)))
        d.draw(show=False)
        ax.text((legs[0] + legs[-1]) / 2, y_top + 0.35, "inverter: three legs of two switches", fontsize=7,
                ha="center", va="bottom")
        ax.text(legs[-1] + 2.0, (y_w0 + y_w1) / 2, "motor windings A, B\nand C, joined at\nthe star point", fontsize=7,
                ha="left", va="center")
        ax.text(legs[-1] + 1.3, (y_top + y_bot) / 2,
                "phase voltages $\\leq V_{max}$ peak\nphase currents $\\leq I_{max}$ peak", fontsize=7,
                ha="left", va="center")
        ax.set_xlim(-1.7, legs[-1] + 5.9)
        ax.set_ylim(y_w1 - 0.5, y_top + 0.9)
        ax.set_aspect("equal")
        ax.axis("off")
        plt.show()


def dq_circuits(point, R_s, pole_pairs, title="an operating point"):
    """Left: the d- and q-axis circuits. Right: the current, flux-linkage and voltage arrows of
    one operating point, each drawn to the same length and marked with its size, and the angle
    phi between voltage and current. `point` holds N_rpm, i_d_A, i_q_A, lambda_d_Wb and
    lambda_q_Wb (a row of a Phase 3 table); the voltages follow from the voltage equations."""
    import schemdraw
    import schemdraw.elements as elm
    w = 2 * np.pi * pole_pairs * point["N_rpm"] / 60
    i = (point["i_d_A"], point["i_q_A"])
    lam = (point["lambda_d_Wb"], point["lambda_q_Wb"])
    u = (R_s * i[0] - w * lam[1], R_s * i[1] + w * lam[0])
    ang = {k: np.degrees(np.arctan2(v[1], v[0])) for k, v in (("i", i), ("u", u))}
    phi = ang["u"] - ang["i"]
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.85), width_ratios=[1.25, 1])
        d = schemdraw.Drawing(canvas=ax, show=False)
        d.config(fontsize=7.5, lw=0.9, color=INK)
        for row, (axis, ind, src) in enumerate((("d", "$L_d$", r"$-\omega_e\lambda_q$"),
                                                ("q", "$L_q$", r"$\omega_e\lambda_d$"))):
            y0, y1 = -row * 3.6, -row * 3.6 - 2.2
            d.add(elm.Dot(open=True).at((0, y0)))
            d.add(elm.Line().at((0, y0)).right().to((0.8, y0)))
            d.add(elm.Resistor().at((0.8, y0)).right().to((3.0, y0)).label("$R_s$"))
            d.add(elm.Inductor2(loops=2).at((3.0, y0)).right().to((5.0, y0)).label(ind))
            d.add(elm.SourceV().at((5.0, y0)).down().to((5.0, y1)).reverse().label(src, loc="bottom", ofst=0.15))
            d.add(elm.Line().at((5.0, y1)).left().to((0, y1)))
            d.add(elm.Dot(open=True).at((0, y1)))
            ax.text(-0.25, y0 - 0.15, "+", fontsize=7.5, ha="right", va="top")
            ax.text(-0.25, y1 + 0.15, "−", fontsize=7.5, ha="right", va="bottom")
            ax.text(-0.35, (y0 + y1) / 2, f"$u_{axis}$", fontsize=8.5, ha="right", va="center")
            _arrow(ax, (0.1, y0 + 0.3), (0.75, y0 + 0.3), lw=0.8, ms=6)
            ax.text(0.42, y0 + 0.4, f"$i_{axis}$", fontsize=7.5, ha="center", va="bottom")
        d.draw(show=False)
        ax.text(2.5, -6.15, r"the $q$-circuit source contains the back-EMF $\omega_e\lambda_{PM}$",
                fontsize=6.5, ha="center", va="top", color=MUTED)
        ax.set_xlim(-1.4, 7.8)
        ax.set_ylim(-6.9, 0.9)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("d- and q-axis circuits", fontsize=8)
        arrows = ((i, COLORS[1], fr"$i$  {np.hypot(*i):.1f} A", (0.02, 0.1)),
                  (lam, COLORS[0], fr"$\lambda$  {np.hypot(*lam):.3f} Wb", (0.18, 0.04)),
                  (u, COLORS[2], fr"$u$  {np.hypot(*u):.1f} V", (-0.1, 0.12)))
        for a, lab in ((0, "$d$"), (90, "$q$")):
            e = _polar_xy(1.0, a)
            _arrow(bx, -1.15 * e * (a == 0), 1.2 * e, color=MUTED, lw=0.7, ms=6)
            bx.text(*(1.3 * e), lab, color=MUTED, fontsize=7.5, ha="center", va="center")
        for v, col, lab, off in arrows:
            e = np.array(v, float) / np.hypot(*v)
            _arrow(bx, (0, 0), e, color=col, lw=2.0, ms=10)
            bx.text(e[0] + off[0], e[1] + off[1], lab, fontsize=7, ha="center", va="bottom")
        bx.add_patch(Arc((0, 0), 0.9, 0.9, theta1=ang["i"], theta2=ang["u"], color=INK, linewidth=0.8))
        bx.text(*_polar_xy(0.56, (ang["i"] + ang["u"]) / 2), r"$\varphi$", fontsize=8.5, ha="center", va="center")
        bx.text(0.0, -0.3, f"{point['N_rpm']:,.0f} rpm: power factor cos φ = {np.cos(np.radians(phi)):.3f}",
                fontsize=6.5, ha="center", va="top")
        bx.set_xlim(-1.35, 1.35)
        bx.set_ylim(-0.45, 1.45)
        bx.set_aspect("equal")
        bx.axis("off")
        bx.set_title(title, fontsize=8)
        fig.align_titles()
        plt.show()


def _voltage(lambda_d, lambda_q, R_s, w, i_d, i_q):
    return R_s * i_d - w * lambda_q(i_d, i_q), R_s * i_q + w * lambda_d(i_d, i_q)


def _base_speed(lambda_d, lambda_q, R_s, pole_pairs, v_max, current):
    """The speed (rpm) at which `current` = (i_d, i_q) needs exactly the voltage v_max."""
    i_d, i_q = current
    ld, lq = float(lambda_d(i_d, i_q)), float(lambda_q(i_d, i_q))
    a2, a1 = ld ** 2 + lq ** 2, 2 * R_s * (i_q * ld - i_d * lq)
    a0 = R_s ** 2 * (i_d ** 2 + i_q ** 2) - v_max ** 2
    w = (-a1 + np.sqrt(a1 ** 2 - 4 * a2 * a0)) / (2 * a2)
    return w * 60 / (2 * np.pi * pole_pairs)


def voltage_limits(lambda_d, lambda_q, R_s, pole_pairs, v_max, i_max, mtpa, low_rpm=3000.0,
                   high_rpm=6000.0):
    """The two limits in the voltage plane (left) and the current plane (right), at low_rpm, at the
    base speed of the MTPA current `mtpa` = (i_d, i_q) and at high_rpm. lambda_d and lambda_q are
    the fitted flux maps, functions of (i_d, i_q). Left: the voltage limit and, shaded for each
    speed, the voltages that the currents within i_max need. Right: the current limit and the
    voltage limit at each speed."""
    n_base = _base_speed(lambda_d, lambda_q, R_s, pole_pairs, v_max, mtpa)
    speeds = (low_rpm, n_base, high_rpm)
    beta = np.radians(np.linspace(90, 180, 721))
    c_d, c_q = i_max * np.cos(beta), i_max * np.sin(beta)
    edge_d = np.concatenate([np.zeros(201), c_d, np.linspace(-i_max, 0, 201)])   # the quarter disc's edge
    edge_q = np.concatenate([np.linspace(0, i_max, 201), c_q, np.zeros(201)])
    g_d, g_q = np.meshgrid(np.linspace(-i_max, 0, 401), np.linspace(0, i_max, 401))
    t = np.linspace(0, 2 * np.pi, 400)
    with plt.rc_context(STYLE):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 3.25), width_ratios=[1.21, 1])
        ax.plot(v_max * np.cos(t), v_max * np.sin(t), color=INK, linestyle="-", linewidth=1.2)
        bx.plot(c_d, c_q, color=INK, linestyle="-", linewidth=1.2)
        handles = [plt.Line2D([], [], color=INK, linewidth=1.2,
                              label=f"limit: {v_max:g} V (left), {i_max:g} A (right)")]
        for k, n in enumerate(speeds):
            st = series_style(k)
            w = 2 * np.pi * pole_pairs * n / 60
            u_d, u_q = _voltage(lambda_d, lambda_q, R_s, w, edge_d, edge_q)
            ax.fill(u_d, u_q, color=st["color"], alpha=0.10, linewidth=0, linestyle="-")
            ax.plot(u_d, u_q, color=st["color"], linestyle=st["linestyle"], linewidth=1.1)
            um = _voltage(lambda_d, lambda_q, R_s, w, np.array(mtpa[0]), np.array(mtpa[1]))
            ax.plot(float(um[0]), float(um[1]), "o", color=COLORS[1], markersize=4.5, markeredgecolor="white",
                    zorder=4)
            u_grid = np.hypot(*_voltage(lambda_d, lambda_q, R_s, w, g_d, g_q))
            if u_grid.max() > v_max:
                bx.contour(g_d, g_q, u_grid, levels=[v_max], colors=[st["color"]],
                           linestyles=[st["linestyle"]], linewidths=1.2)
            label = f"base speed, about {round(n, -1):,.0f} rpm" if k == 1 else f"{n:,.0f} rpm"
            if u_grid.max() <= v_max:
                label += " (right: all within reach)"
            handles.append(plt.Line2D([], [], color=st["color"], linestyle=st["linestyle"], linewidth=1.1,
                                      label=label))
        bx.plot(*mtpa, "o", color=COLORS[1], markersize=4.5, markeredgecolor="white", zorder=4)
        handles.append(plt.Line2D([], [], color=COLORS[1], linestyle="none", marker="o", markeredgecolor="white",
                                  label="MTPA current and its voltage"))
        ax.axhline(0, color=MUTED, linewidth=0.5)
        ax.axvline(0, color=MUTED, linewidth=0.5)
        ax.set_xlim(-1.7 * v_max, 1.2 * v_max)
        ax.set_ylim(-1.2 * v_max, 1.2 * v_max)
        ax.set(xlabel=r"$u_d$ (V)", ylabel=r"$u_q$ (V)")
        ax.set_title(f"voltage plane: the voltages that\nthe currents within {i_max:g} A need", fontsize=7.5)
        bx.set_xlim(-i_max, 0)
        bx.set_ylim(0, i_max)
        bx.set(xlabel=r"$i_d$ (A)", ylabel=r"$i_q$ (A)")
        bx.set_title("current plane: the currents\nwithin reach at each speed", fontsize=7.5)
        for a in (ax, bx):
            a.set_aspect("equal")
            a.tick_params(labelsize=7)
        fig.legend(handles=handles, loc="outside lower center", ncols=2, fontsize=6.5, handlelength=2.2)
        plt.show()


def operating_regimes(lambda_d, lambda_q, torque, R_s, pole_pairs, v_max, i_max, snapshots, step=5.0):
    """The chosen current at three speeds, one panel each: constant-torque curves of the fitted
    `torque` (a function of i_d, i_q) every `step` N m, the current limit, the voltage limit at
    that speed, the chosen point and its torque curve. `snapshots` are rows of a Phase 2
    trajectory with N_rpm, i_d_A, i_q_A, T_em_Nm and regime."""
    g_d, g_q = np.meshgrid(np.linspace(-i_max, 0, 401), np.linspace(0, i_max, 401))
    t_grid = torque(g_d, g_q)
    beta = np.radians(np.linspace(90, 180, 721))
    levels = np.arange(step, np.nanmax(t_grid), step)
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, len(snapshots), figsize=(WIDTH, 2.75), sharey=True)
        for ax, row in zip(axs, snapshots):
            n = float(row["N_rpm"])
            ax.contour(g_d, g_q, t_grid, levels=levels, colors=[MUTED], linewidths=0.55)
            ax.contour(g_d, g_q, t_grid, levels=[float(row["T_em_Nm"])], colors=[COLORS[1]], linewidths=1.2)
            ax.plot(i_max * np.cos(beta), i_max * np.sin(beta), color=INK, linestyle="-", linewidth=1.1)
            w = 2 * np.pi * pole_pairs * n / 60
            u_grid = np.hypot(*_voltage(lambda_d, lambda_q, R_s, w, g_d, g_q))
            if u_grid.max() > v_max:
                ax.contour(g_d, g_q, u_grid, levels=[v_max], colors=[COLORS[0]], linestyles=["--"],
                           linewidths=1.2)
            else:
                ax.text(-0.04 * i_max, 0.04 * i_max, "voltage limit lies\nbeyond these currents", fontsize=6,
                        color=MUTED, ha="right", va="bottom",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            ax.plot(row["i_d_A"], row["i_q_A"], "o", color=COLORS[1], markersize=5, markeredgecolor="white",
                    zorder=4)
            ax.set_title(f"{_REGIME.get(row['regime'], row['regime'])}\n{n:,.0f} rpm, {row['T_em_Nm']:.1f} N m",
                         fontsize=7.5)
            ax.set_xlim(-i_max, 0)
            ax.set_ylim(0, i_max)
            ax.set_aspect("equal")
            ax.set_xlabel(r"$i_d$ (A)")
            ax.tick_params(labelsize=7)
        axs[0].set_ylabel(r"$i_q$ (A)")
        handles = [plt.Line2D([], [], color=INK, linewidth=1.1, label="current limit"),
                   plt.Line2D([], [], color=COLORS[0], linestyle="--", linewidth=1.2, label="voltage limit"),
                   plt.Line2D([], [], color=COLORS[1], linewidth=1.2, label="torque of the chosen point"),
                   plt.Line2D([], [], color=MUTED, linewidth=0.55, label=f"constant torque, every {step:g} N m")]
        fig.legend(handles=handles, loc="outside lower center", ncols=2, fontsize=6.5, handlelength=2.2)
        plt.show()


# ---------------------------------------------------------------------------
# Chapter 3, Sections 3.3 and 3.4: how the datasets are made and what they
# hold (added 2026-11-02). Every function takes stored values as arguments.
# Maps of one quantity share one banded scale (ETA_LEVELS, PF_LEVELS) whose
# lightest band is still darker than the page; grey marks the empty cells of
# a normalised map.
# ---------------------------------------------------------------------------

import re  # noqa: E402
import warnings  # noqa: E402

from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ETA_LEVELS = (0.0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0)
PF_LEVELS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
STD_LEVELS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15)
EMPTY = "#cfcdc5"


def _bands(levels, empty=None, white_first=False):
    """Colour map and norm of a banded scale, one shade of the sequential hue per interval of
    `levels`. NaN cells take `empty` (None: left blank); white_first leaves the first band white."""
    n = len(levels) - 1
    shades = [tuple(c) for c in SEQUENTIAL(np.linspace(0.16, 1.0, n - 1 if white_first else n))]
    cmap = ListedColormap(([(1.0, 1.0, 1.0, 1.0)] if white_first else []) + shades)
    cmap.set_bad(empty if empty is not None else (0.0, 0.0, 0.0, 0.0))
    return {"cmap": cmap, "norm": BoundaryNorm(levels, n)}


def _band_bar(fig, im, ax, levels, label, fmt="{:g}", **kw):
    """A colour bar with one tick per band edge."""
    cb = fig.colorbar(im, ax=ax, **kw)
    cb.set_ticks(levels, labels=[fmt.format(v) for v in levels])
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_label(label, fontsize=7.5)
    return cb


def _norm_map(ax, grid, scale):
    """One map on the normalised grid (torque rows x speed columns, both axes 0 to 1), each
    cell centred on its grid value."""
    grid = np.asarray(grid, dtype=float)
    dy, dx = 0.5 / (grid.shape[0] - 1), 0.5 / (grid.shape[1] - 1)
    im = ax.imshow(np.ma.masked_invalid(grid), origin="lower", aspect="auto", interpolation="nearest",
                   extent=(-dx, 1 + dx, -dy, 1 + dy), **scale)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_yticklabels(["0", "0.5", "1"])
    return im


_NORM_X, _NORM_Y = r"$N/N_{\max}$", r"$T/T_{env}(N)$"


def _num(v):
    """A current or torque as the text writes it: one decimal at most, a true minus sign."""
    return f"{v:.1f}".rstrip("0").rstrip(".").replace("-", "−")


# ----------------------------------------------------------------- Figure 1
def _fem_drawing(path):
    """Nodes, segments, arc segments and block labels of a FEMM .fem file."""
    lines = open(path, errors="replace").read().splitlines()

    def table(key):
        for k, s in enumerate(lines):
            m = re.match(r"\s*\[%s\]\s*=\s*(\d+)" % key, s, re.I)
            if m:
                return [r.split() for r in lines[k + 1:] if r.strip()][:int(m.group(1))]
        raise ValueError(f"{path} has no [{key}] table")

    def names(tag):
        return [s.split("=", 1)[1].strip().strip('"') for s in lines if re.match(r"\s*<%s>" % tag, s, re.I)]

    nodes = np.array([[float(r[0]), float(r[1])] for r in table("NumPoints")])
    segments = [(int(r[0]), int(r[1])) for r in table("NumSegments")]
    arcs = [(int(r[0]), int(r[1]), float(r[2])) for r in table("NumArcSegments")]
    blocks, circuits = names("BlockName"), names("CircuitName")
    labels = []
    for r in table("NumBlockLabels"):
        b, c = int(r[2]), int(r[4])
        labels.append({"xy": np.array([float(r[0]), float(r[1])]),
                       "block": blocks[b - 1] if 0 < b <= len(blocks) else "",
                       "circuit": circuits[c - 1] if 0 < c <= len(circuits) else "",
                       "magdir": float(r[5]), "turns": float(r[7])})
    return nodes, segments, arcs, labels


def _arc_xy(p0, p1, degrees, n=24):
    """Points of a FEMM arc segment, counter-clockwise from p0 to p1 through `degrees`."""
    d = p1 - p0
    chord = np.hypot(*d)
    centre = (p0 + p1) / 2 + np.array([-d[1], d[0]]) / chord * (chord / 2) / np.tan(np.radians(degrees) / 2)
    start = np.degrees(np.arctan2(p0[1] - centre[1], p0[0] - centre[0]))
    return centre + _polar_xy(np.hypot(*(p0 - centre)), start + degrees * np.linspace(0, 1, n))


def _rotate(xy, degrees):
    t = np.radians(degrees)
    return np.asarray(xy) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


def cross_sections(models, titles, magnet="NdFeB_42"):
    """The motors as FEMM builds them, at theta_e = 0, side by side. models: one tuple
    (fem_path, geometry, kind) per panel, kind "ipm24" (24 slots, flat magnets with air pockets) or
    "fscw12" (12 slots, surface magnets), geometry from config.py; every motor has its own scale.
    A model saved at another rotor angle is turned back by the angle of its magnets. Labels give each
    slot's phase and the sign of its coil side, arrows the magnetisation; green lines are the d-axis
    (solid) and q-axis (dashed), drawn in the rotor and beyond the stator, and the orange arrow is the
    axis of phase A. A bar gives the scale."""
    from data_gen.geometry_fscw12 import magnet_local    # Chapter 3's data code, so imported only here
    from data_gen.geometry_ipm24 import pole_local
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(1, len(models), figsize=(WIDTH, 2.75))
        for ax, (path, g, kind), title in zip(np.atleast_1d(axs), models, titles):
            lim = 1.3 * g.R_stator_outer
            nodes, segments, arcs, labels = _fem_drawing(path)
            mags = [b for b in labels if b["block"] == magnet]
            pitch = 360.0 / len(mags)
            phi = np.degrees([np.arctan2(b["xy"][1], b["xy"][0]) for b in mags])
            alpha = float(np.median((phi - g.rotor_offset_deg + pitch / 2) % pitch - pitch / 2))
            rotor = np.hypot(*nodes.T) <= g.R_rotor_outer + 1e-3
            nodes[rotor] = _rotate(nodes[rotor], -alpha)
            for b in labels:
                if np.hypot(*b["xy"]) < g.R_rotor_outer:
                    b["xy"], b["magdir"] = _rotate(b["xy"], -alpha), b["magdir"] - alpha
            inside = np.hypot(*nodes.T) <= g.R_stator_outer + 0.5
            for i, j in segments:
                if inside[i] and inside[j]:
                    ax.plot(*nodes[[i, j]].T, color=INK, linewidth=0.5, linestyle="-")
            for i, j, a in arcs:
                if inside[i] and inside[j]:
                    ax.plot(*_arc_xy(nodes[i], nodes[j], a).T, color=INK, linewidth=0.5, linestyle="-")
            for b in labels:
                if b["block"] == magnet:
                    a = np.degrees(np.arctan2(b["xy"][1], b["xy"][0]))
                    m = _polar_xy(1.0, b["magdir"])
                    if kind == "ipm24":
                        poly = _rotate(pole_local(g)["magnet"], a)
                        c = (g.R_rotor_outer - g.magnet_inset - g.magnet_thickness / 2) * _polar_xy(1.0, a)
                        tail, head = c - 6.0 * m, c + 6.0 * m
                    else:
                        q = magnet_local(g)
                        e = np.degrees(np.arctan2(q["outer"][1], q["outer"][0]))
                        face = [_polar_xy(g.R_rotor_outer, t) for t in np.linspace(e, -e, 15)]
                        poly = _rotate(np.array([q["inner"], *face, q["inner"] * [1, -1]]), a)
                        ends = (_polar_xy(g.R_rotor_outer - 1.35 * g.magnet_thickness, a),
                                _polar_xy(g.R_rotor_outer + 0.1, a))
                        tail, head = ends if np.dot(m, _polar_xy(1.0, a)) > 0 else ends[::-1]
                    ax.add_patch(Polygon(poly, closed=True, zorder=1, **_MAGNET))
                    _arrow(ax, tail, head, lw=0.9, ms=6, zorder=4)
                elif b["circuit"]:
                    ax.text(*b["xy"], b["circuit"][-1] + ("+" if b["turns"] > 0 else "−"),
                            fontsize=5 if kind == "ipm24" else 4.1, ha="center", va="center", color=INK)
            d = g.rotor_offset_deg
            q = d + 90.0 / g.num_pole_pairs
            r0, r1, r2 = g.R_rotor_outer, g.R_stator_outer, 1.15 * g.R_stator_outer
            for ang, style in ((d, "-"), (q, "--")):
                for ra, rb in ((0.0, r0), (r1, r2)):
                    ax.plot(*_polar_xy(np.array([ra, rb]), ang).T, color=COLORS[2], linestyle=style,
                            linewidth=1.1, zorder=3)
            _arrow(ax, _polar_xy(r1, d), _polar_xy(r2, d), color=COLORS[1], lw=1.4, ms=8, zorder=5)
            ax.text(*_polar_xy(1.22 * r1, q), "q", color=COLORS[2], fontsize=8.5, ha="center", va="center")
            ax.text(*_polar_xy(1.22 * r1, d + 6.0), "d", color=COLORS[2], fontsize=8.5, ha="center",
                    va="center")
            ax.text(*_polar_xy(1.22 * r1, d - 6.0), "A", color=COLORS[1], fontsize=8.5, ha="center",
                    va="center")
            x0, y0 = -0.95 * lim, -0.95 * lim
            ax.plot([x0, x0 + 50], [y0, y0], color=INK, linewidth=1.5, solid_capstyle="butt")
            ax.text(x0 + 25, y0 + 0.03 * lim, "50 mm", fontsize=6.5, ha="center", va="bottom")
            ax.set_aspect("equal")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.axis("off")
            ax.set_title(title)
        plt.show()


# ----------------------------------------------------------------- Figure 2
def torque_vs_position(sweep):
    """Torque at the six rotor positions of the dataset, one series per current vector, with its
    mean (dotted). sweep: one row per solve with i_d and i_q (A), theta_e (electrical degrees) and
    T (N m); the value at 0 degrees is repeated at 60, where the period ends."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
        lines = []
        for k, ((i_d, i_q), g) in enumerate(sweep.groupby(["i_d", "i_q"], sort=False)):
            g, st = g.sort_values("theta_e"), series_style(k)
            x, y = np.append(g["theta_e"], 60.0), np.append(g["T"], g["T"].iloc[0])   # 60 deg repeats 0 deg
            lines += ax.plot(x, y, color=st["color"], linestyle="-", linewidth=1.1,
                             label=f"({_num(round(i_d, 1))}, {_num(round(i_q, 1))}) A")
            ax.plot(g["theta_e"], g["T"], color=st["color"], linestyle="none", marker=st["marker"], markersize=5)
            ax.axhline(g["T"].mean(), color=st["color"], linestyle=":", linewidth=1.2)
        handles = lines + [plt.Line2D([], [], color=MUTED, linestyle=":", linewidth=1.2,
                                      label="mean of the six positions")]
        fig.legend(handles=handles, loc="outside upper center", ncols=4, fontsize=7, handlelength=2.4)
        ax.set_xticks(np.arange(0, 61, 10))
        ax.set_ylim(min(0, 1.4 * sweep["T"].min()), 1.1 * sweep["T"].max())
        ax.set_xlabel(r"rotor position $\theta_e$ (electrical degrees)")
        ax.set_ylabel("torque (N m)")
        plt.show()


# ----------------------------------------------------------------- Figure 3
def phase1_fits(samples, lambda_d, lambda_q, torque, i_max):
    """The fitted flux linkages and torque over the plane of currents, one panel each, with the
    averaged FEMM samples (columns i_d_A, i_q_A) as dots. lambda_d, lambda_q and torque are
    functions of (i_d, i_q). lambda_d, which changes sign, is drawn on the blue-orange scale."""
    g_d, g_q = np.meshgrid(np.linspace(-i_max, 0, 201), np.linspace(0, i_max, 201))
    panels = ((lambda_d, r"flux linkage $\lambda_d$ (Wb)", 0.025, True),
              (lambda_q, r"flux linkage $\lambda_q$ (Wb)", 0.025, False),
              (torque, r"torque $T$ (N m)", 5.0, False))
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.45), sharey=True)
        for ax, (f, title, step, signed) in zip(axs, panels):
            z = f(g_d, g_q)
            lo, hi = np.floor(z.min() / step) * step, np.ceil(z.max() / step) * step
            if signed:
                top = max(-lo, hi)
                levels, cmap = np.arange(-top, top + step / 2, step), DIVERGING
            else:
                levels, cmap = np.arange(lo, hi + step / 2, step), SEQUENTIAL
            cs = ax.contourf(g_d, g_q, z, levels=levels, cmap=cmap)
            ax.contour(g_d, g_q, z, levels=levels, colors="white", linewidths=0.4, linestyles="solid")
            ax.plot(samples["i_d_A"], samples["i_q_A"], "o", color=INK, markersize=3.5, clip_on=False,
                    zorder=4)
            cb = fig.colorbar(cs, ax=ax, location="bottom", shrink=0.92, aspect=16, pad=0.02)
            cb.ax.xaxis.set_major_locator(MaxNLocator(4))
            cb.ax.tick_params(labelsize=6.5, length=2)
            ax.set_title(title, fontsize=7.5)
            ax.set_xlabel(r"$i_d$ (A)")
            ax.set_aspect("equal")
            ax.xaxis.set_major_locator(MaxNLocator(3))
        axs[0].set_ylabel(r"$i_q$ (A)")
        plt.show()


# ----------------------------------------------------------------- Figure 4
def phase2_envelope(trajectory, lambda_d, lambda_q, R_s, pole_pairs, v_max, i_max,
                    speeds=(4000.0, 5500.0, 7000.0)):
    """Phase 2 for one design, coloured by regime: the envelope, the largest torque at each speed
    (left); the chosen current in the plane of currents with the current limit and the voltage
    limit at `speeds` (middle); the magnitude of the voltage with its limit (right).
    trajectory: the Phase 2 table (N_rpm, i_d_A, i_q_A, T_em_Nm, U_mag_V, regime); lambda_d and
    lambda_q are the fitted flux maps, functions of (i_d, i_q)."""
    feas = trajectory[trajectory["regime"] != "infeasible"]
    g_d, g_q = np.meshgrid(np.linspace(-i_max, 0, 401), np.linspace(0, i_max, 401))
    beta = np.radians(np.linspace(90, 180, 361))
    with plt.rc_context(STYLE):
        fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(WIDTH, 2.3), width_ratios=[1, 1.3, 1])
        for k, regime in enumerate(("MTPA", "FW", "MTPV")):
            g = feas[feas["regime"] == regime]
            st = series_style(k)
            kw = {"linestyle": "none", "marker": st["marker"], "color": st["color"], "markersize": 3}
            ax.plot(g["N_rpm"], g["T_em_Nm"], label=_REGIME[regime], **kw)
            bx.plot(g["i_d_A"], g["i_q_A"], zorder=3, **kw)
            cx.plot(g["N_rpm"], g["U_mag_V"], **kw)
        bx.plot(i_max * np.cos(beta), i_max * np.sin(beta), color=INK, linestyle="-", linewidth=1.0)
        bx.text(*_polar_xy(0.86 * i_max, 99.0), f"{i_max:g} A", fontsize=6.5, ha="center", va="center")
        for k, n in enumerate(speeds):
            w = 2 * np.pi * pole_pairs * n / 60
            u = np.hypot(*_voltage(lambda_d, lambda_q, R_s, w, g_d, g_q))
            cs = bx.contour(g_d, g_q, u, levels=[v_max], colors=[MUTED], linestyles=[LINESTYLES[k + 1]],
                            linewidths=0.9)
            line = max(cs.allsegs[0], key=len)
            at = line[np.argmin(np.abs(line[:, 0] + 0.22 * i_max))]
            bx.clabel(cs, fmt={v_max: f"{n:,.0f} rpm"}, manual=[tuple(at)], fontsize=6, inline=True,
                      inline_spacing=2)
        cx.axhline(v_max, color=MUTED, linestyle="--", linewidth=0.9)
        cx.text(0.97, v_max * 0.94, f"{v_max:g} V", transform=cx.get_yaxis_transform(), fontsize=6.5,
                ha="right", va="top", color=MUTED)
        ax.set(xlabel="speed (rpm)", ylabel="torque (N m)")
        bx.set(xlabel=r"$i_d$ (A)", ylabel=r"$i_q$ (A)", xlim=(-i_max, 0), ylim=(0, i_max))
        bx.set_aspect("equal")
        cx.set(xlabel="speed (rpm)", ylabel=r"voltage $|u|$ (V)")
        for a in (ax, cx):
            a.xaxis.set_major_locator(MaxNLocator(2))
        for a in (ax, bx, cx):
            a.tick_params(labelsize=7)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=7)
        plt.show()


# ----------------------------------------------------------------- Figure 5 (and 3.1's teaser)
def efficiency_maps(N_rpm, T_Nm, eta, pf=None, points=None, envelope=None, mark=None, point_color=None):
    """The maps of one design in rpm and N m on the banded scales: the efficiency (left) and, if
    pf is given, the power factor (right). eta and pf: grids (torques x speeds), NaN outside the
    map. points: the Phase 3 points (N_rpm, T_em_Nm, eta), as circles coloured by their
    efficiency or in point_color; envelope: (speeds, torques) of Phase 2; mark: (speed, torque)
    of one point, framed by a square."""
    quantities = [(eta, "efficiency", ETA_LEVELS)] + ([(pf, "power factor", PF_LEVELS)] if pf is not None else [])
    t_top = max(np.nanmax(T_Nm), np.nanmax(envelope[1]) if envelope is not None else 0,
                np.nanmax(points["T_em_Nm"]) if points is not None else 0)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(1, len(quantities), figsize=(WIDTH, 2.75), sharey=True, squeeze=False)
        axs = axs[0]
        handles = {}
        for k, (ax, (grid, label, levels)) in enumerate(zip(axs, quantities)):
            scale = _bands(levels)
            im = ax.pcolormesh(N_rpm, T_Nm, np.ma.masked_invalid(np.asarray(grid, float)), shading="nearest",
                               **scale)
            _band_bar(fig, im, ax, levels, label, shrink=0.95, aspect=22, pad=0.02)
            if envelope is not None:
                handles["envelope"], = ax.plot(*envelope, color=INK, linewidth=1.1, linestyle="-",
                                               label="envelope (Phase 2)")
            if k == 0 and points is not None:
                kw = ({"color": point_color} if point_color is not None else
                      {"c": points["eta"], **_bands(ETA_LEVELS)})
                ax.scatter(points["N_rpm"], points["T_em_Nm"], s=17, edgecolors=INK, linewidths=0.6, zorder=3,
                           **kw)
                handles["points"] = plt.Line2D([], [], linestyle="none", marker="o", markersize=4.5,
                                               markerfacecolor=point_color or SEQUENTIAL(0.55),
                                               markeredgecolor=INK, markeredgewidth=0.6,
                                               label="Phase 3 points (FEMM)")
            if k == 0 and mark is not None:
                handles["mark"], = ax.plot(*mark, linestyle="none", marker="s", markersize=8.5,
                                           markerfacecolor="none", markeredgecolor=COLORS[1], markeredgewidth=1.4,
                                           zorder=4, label="worked example")
            ax.set_xlabel("speed (rpm)")
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.set_xlim(0, max(np.nanmax(N_rpm), np.nanmax(envelope[0]) if envelope is not None else 0))
            ax.set_ylim(0, 1.06 * t_top)
        axs[0].set_ylabel("torque (N m)")
        if handles:
            order = [handles[k] for k in ("points", "mark", "envelope") if k in handles]
            fig.legend(handles=order, loc="outside lower center", ncols=len(order), fontsize=7)
        plt.show()


# ----------------------------------------------------------------- Figure 6
def normalised_maps(panels):
    """Maps on the normalised grid side by side: speed in units of the top speed, torque in
    units of the envelope at each speed. panels: one (grid, quantity, title) per panel, quantity
    "efficiency" or "power factor"; empty cells are grey."""
    levels = {"efficiency": ETA_LEVELS, "power factor": PF_LEVELS}
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(1, len(panels), figsize=(WIDTH, 2.55), sharey=True)
        axs = np.atleast_1d(axs)
        for ax, (grid, quantity, title) in zip(axs, panels):
            im = _norm_map(ax, grid, _bands(levels[quantity], EMPTY))
            _band_bar(fig, im, ax, levels[quantity], quantity, shrink=0.95, aspect=22, pad=0.03)
            ax.set_title(title, fontsize=7.5)
            ax.set_xlabel(_NORM_X)
        axs[0].set_ylabel(_NORM_Y)
        fig.legend(handles=[Patch(facecolor=EMPTY, edgecolor="none", label="empty cell")],
                   loc="outside lower center", fontsize=7)
        plt.show()


# ----------------------------------------------------------------- Figure 7
_DIMENSIONS = (("back_iron", "stator yoke (mm)"), ("tooth_width", "tooth width (mm)"),
               ("tooth_tip_depth", "tooth-tip depth (mm)"), ("slot_opening", "slot opening (mm)"),
               ("air_gap", "air gap (mm)"), ("stack_length_mm", "stack length (mm)"),
               ("R_rotor_outer", "rotor radius (mm)"), ("magnet_inset", "magnet depth (mm)"),
               ("magnet_thickness", "magnet thickness (mm)"), ("magnet_half_width", "half magnet width (mm)"),
               ("barrier_angle_deg", "air-pocket angle (°)"), ("bridge", "bridge (mm)"),
               ("slot_depth", "slot depth (mm)"), ("split", "split ratio"))
_MOTORS = (("ipm", "IPM"), ("fscw", "FSCW"))


def design_parameters(table, bounds):
    """Histograms of the twelve sampled IPM dimensions and of two derived ones, slot depth and split
    ratio. table: one row per design with the columns of _DIMENSIONS; bounds: {column: (low, high)},
    the sampling bounds, whose ten equal bins each histogram uses; a dimension without bounds is a
    derived one."""
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(3, 5, figsize=(WIDTH, 4.6))
        for ax, (col, label) in zip(axs.flat, _DIMENSIONS):
            values, sampled = table[col], bounds.get(col)
            lo, hi = sampled if sampled else (values.min(), values.max())
            ax.hist(values, bins=np.linspace(lo, hi, 11), color=COLORS[0] if sampled else COLORS[2],
                    edgecolor="white", linewidth=0.4)
            if sampled:
                ax.axhline(len(values) / 10, color=INK, linestyle="--", linewidth=0.9)
            ax.set_xlabel(label.replace(" (", "\n("), fontsize=6.3)        # the unit on its own line: narrow panels
            ax.tick_params(labelsize=6.5)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        for ax in axs[:, 0]:
            ax.set_ylabel("designs", fontsize=7.5)
        axs[2, 4].axis("off")
        axs[2, 4].legend(handles=[Patch(facecolor=COLORS[0], label="sampled dimension"),
                                  Patch(facecolor=COLORS[2], label="derived dimension"),
                                  plt.Line2D([], [], color=INK, linestyle="--", linewidth=0.9, label="an even spread")],
                         loc="center", fontsize=7, frameon=False)
        plt.show()


# ----------------------------------------------------------------- Figure 8
_CONSTANTS = (("lambda_pm", r"$\lambda_{PM}$ (Wb)"), ("L_d", r"$L_d$ (mH)"), ("L_q", r"$L_q$ (mH)"),
              ("Lq_Ld", r"$L_q/L_d$"), ("R_s", r"$R_s$ ($\Omega$)"), ("T_max", r"$T_{\max}$ (N m)"),
              ("N_base", r"$N_{base}$ (rpm)"))


def machine_constants(table, columns=_CONSTANTS):
    """Box plots of per-design values, IPM against FSCW, one panel per entry of columns
    [(column, title)], in two rows: the box spans the middle half of the designs, the orange line is
    the median, the whiskers reach the 1st and 99th percentiles, circles are the designs beyond them.
    A panel whose values span more than a factor of 6 has a logarithmic axis. table: one row per
    design with motor ("ipm" or "fscw")."""
    top = (len(columns) + 1) // 2
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 3.9))
        rows = fig.subfigures(2, 1, hspace=0.04)
        axs = list(rows[0].subplots(1, top)) + list(np.atleast_1d(rows[1].subplots(1, len(columns) - top)))
        for ax, (col, title) in zip(axs, columns):
            data = [table.loc[table["motor"] == m, col].dropna() for m, _ in _MOTORS]
            ax.boxplot(data, tick_labels=[name for _, name in _MOTORS], widths=0.5, whis=(1, 99),
                       medianprops={"color": COLORS[1], "linewidth": 1.5},
                       boxprops={"color": INK, "linewidth": 0.8}, whiskerprops={"color": INK, "linewidth": 0.8},
                       capprops={"color": INK, "linewidth": 0.8},
                       flierprops={"marker": "o", "markersize": 1.8, "markerfacecolor": "none",
                                   "markeredgecolor": MUTED, "markeredgewidth": 0.4})
            lo, hi = min(d.min() for d in data), max(d.max() for d in data)
            if hi > 6 * lo:
                ax.set_yscale("log")
                steps = [s * 10.0 ** e for e in range(-5, 7) for s in (1, 2, 5)]
                ticks = [v for v in steps if lo * .9 <= v <= hi * 1.1]
                if len(ticks) > 6:                       # keep the powers of ten, or those and their fives
                    ticks = [v for v in ticks if f"{v:e}"[0] in ("1" if hi > 300 * lo else "15")]
                ax.set_yticks(ticks, [f"{v:,.10g}" for v in ticks])
                ax.minorticks_off()
            else:
                ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_title(title, fontsize=7.5)
            ax.tick_params(labelsize=7)
        plt.show()


# ----------------------------------------------------------------- Figure 9
_INPUTS = {"ipm": (("back_iron", "stator\nyoke"), ("tooth_width", "tooth\nwidth"), ("tooth_tip_depth", "tip\ndepth"),
                   ("slot_opening", "slot\nopening"), ("air_gap", "air\ngap"), ("stack_length_mm", "stack\nlength"),
                   ("R_rotor_outer", "rotor\nradius"), ("magnet_inset", "magnet\ndepth"),
                   ("magnet_thickness", "magnet\nthickn."), ("magnet_half_width", "magnet\nwidth"),
                   ("barrier_angle_deg", "pocket\nangle"), ("bridge", "bridge")),
           "fscw": (("back_iron", "stator\nyoke"), ("tooth_width", "tooth\nwidth"), ("tooth_tip_depth", "tip\ndepth"),
                    ("slot_opening", "slot\nopening"), ("air_gap", "air\ngap"), ("stack_length_mm", "stack\nlength"),
                    ("R_rotor_outer", "rotor\nradius"), ("magnet_thickness", "magnet\nthickn."),
                    ("magnet_width", "magnet\nwidth"), ("magnet_gap", "magnet\ndistance"))}
_OUTPUTS = (("lambda_pm", r"$\lambda_{PM}$"), ("L_d", r"$L_d$"), ("L_q", r"$L_q$"), ("R_s", r"$R_s$"),
            ("T_max", r"$T_{\max}$"), ("N_base", r"$N_{base}$"), ("eta_max", r"$\eta_{\max}$"))


def rank_correlations(table):
    """Spearman rank correlations between each motor's own dimensions (columns) and the per-design
    values of _OUTPUTS (rows), one panel per motor, on the blue-orange scale with each value written
    in its cell. table: one row per design with motor ("ipm" or "fscw")."""
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(len(_MOTORS), 1, figsize=(WIDTH, 5.3))
        for ax, (m, name) in zip(axs, _MOTORS):
            t = table[table["motor"] == m]
            cols, rows = [c for c, _ in _INPUTS[m]], [c for c, _ in _OUTPUTS]
            rho = t[cols + rows].corr(method="spearman").loc[rows, cols].to_numpy()
            im = ax.imshow(rho, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
            _cell_values(ax, rho, im, fmt="{:+.2f}")
            for text in ax.texts:
                text.set_fontsize(6.2)
            ax.set_xticks(range(len(cols)), [label for _, label in _INPUTS[m]], fontsize=5.8)
            ax.set_yticks(range(len(rows)), [label for _, label in _OUTPUTS], fontsize=7.5)
            ax.set_title(f"{name}, {len(t):,} designs")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
        cb = fig.colorbar(im, ax=axs, shrink=0.6, aspect=18, pad=0.02)
        cb.set_label("Spearman rank correlation", fontsize=7.5)
        cb.ax.tick_params(labelsize=6.5)
        plt.show()


# ----------------------------------------------------------------- Figure 10
def maps_across_designs(samples, by_quantity=False):
    """The normalised maps of each sample averaged cell by cell, one row per sample: the mean
    efficiency, its standard deviation across the designs and the mean power factor, each column
    on its own banded scale. samples: {name: (eta_grids, pf_grids)}, arrays (designs x torques x
    speeds) with NaN in empty cells; a cell empty in every design stays grey. by_quantity turns
    the layout round: one row per quantity, each with its own colour bar, one column per sample."""
    cols = (("mean efficiency", ETA_LEVELS), ("standard deviation\nof the efficiency", STD_LEVELS),
            ("mean power factor", PF_LEVELS))
    if by_quantity:
        with plt.rc_context({**STYLE, "axes.grid": False}):
            fig, axs = plt.subplots(3, len(samples), figsize=(WIDTH, 6.2), sharex=True, sharey=True,
                                    squeeze=False)
            for c, (name, (eta, pf)) in enumerate(samples.items()):
                eta, pf = np.asarray(eta, float), np.asarray(pf, float)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    grids = (np.nanmean(eta, axis=0), np.nanstd(eta, axis=0), np.nanmean(pf, axis=0))
                axs[0, c].set_title(f"{name}, {len(eta):,} designs")
                for r, ((label, levels), grid) in enumerate(zip(cols, grids)):
                    im = _norm_map(axs[r, c], grid, _bands(levels, EMPTY))
                    if c == len(samples) - 1:
                        _band_bar(fig, im, axs[r, :], levels, label, shrink=0.95, aspect=14, pad=0.03)
                axs[-1, c].set_xlabel(_NORM_X)
            for r in range(3):
                axs[r, 0].set_ylabel(_NORM_Y)
            fig.legend(handles=[Patch(facecolor=EMPTY, edgecolor="none", label="empty in every design")],
                       loc="outside lower center", fontsize=7)
            plt.show()
        return
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(len(samples), 3, figsize=(WIDTH, 1.6 * len(samples) + 0.95), sharex=True,
                                sharey=True, squeeze=False)
        for r, (name, (eta, pf)) in enumerate(samples.items()):
            eta, pf = np.asarray(eta, float), np.asarray(pf, float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                grids = (np.nanmean(eta, axis=0), np.nanstd(eta, axis=0), np.nanmean(pf, axis=0))
            for c, ((title, levels), grid) in enumerate(zip(cols, grids)):
                im = _norm_map(axs[r, c], grid, _bands(levels, EMPTY))
                if r == 0:
                    axs[r, c].set_title(title, fontsize=7.5)
                if r == len(samples) - 1:
                    axs[r, c].set_xlabel(_NORM_X)
                    _band_bar(fig, im, axs[:, c], levels, "", shrink=0.92, aspect=28, pad=0.025)
            axs[r, 0].set_ylabel(f"{name}\n{_NORM_Y}")
        fig.legend(handles=[Patch(facecolor=EMPTY, edgecolor="none", label="empty in every design")],
                   loc="outside lower center", fontsize=7)
        plt.show()


# ----------------------------------------------------------------- Figure 11
def design_maps(designs):
    """Efficiency maps of a few designs in rpm and N m, side by side, each with its own torque
    scale and one shared banded colour scale. designs: one (title, N_rpm, T_Nm, eta, envelope)
    per panel; eta is NaN outside the map, envelope is (speeds, torques)."""
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(1, len(designs), figsize=(WIDTH, 2.55))
        for ax, (title, N, T, eta, env) in zip(axs, designs):
            im = ax.pcolormesh(N, T, np.ma.masked_invalid(np.asarray(eta, float)), shading="nearest",
                               **_bands(ETA_LEVELS))
            ax.plot(*env, color=INK, linewidth=1.1, linestyle="-")
            ax.set_title(title, fontsize=7.5)
            ax.set_xlabel("speed (rpm)")
            ax.set_xlim(0, max(np.nanmax(N), np.nanmax(env[0])))
            ax.set_ylim(0, 1.06 * max(np.nanmax(T), np.nanmax(env[1])))
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(labelsize=7)
        axs[0].set_ylabel("torque (N m)")
        _band_bar(fig, im, axs, ETA_LEVELS, "efficiency", shrink=0.9, aspect=22, pad=0.02)
        fig.legend(handles=[plt.Line2D([], [], color=INK, linewidth=1.1, label="envelope (Phase 2)")],
                   loc="outside lower center", fontsize=7)
        plt.show()


def eta_pf_maps(designs):
    """Efficiency (top row) and power factor (bottom row) of a few designs in rpm and N m, one
    column per design, each with its own torque scale and one banded colour scale per row.
    designs: one (title, N_rpm, T_Nm, eta, pf, envelope) per column; N_rpm and T_Nm give the
    position of every cell (2-D, as when a normalised map is put back on its design's
    envelope), eta and pf are NaN in empty cells, envelope is (speeds, torques)."""
    rows = ((3, ETA_LEVELS, "efficiency"), (4, PF_LEVELS, "power factor"))
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(2, len(designs), figsize=(WIDTH, 4.6), squeeze=False)
        for c, d in enumerate(designs):
            title, N, T, env = d[0], d[1], d[2], d[5]
            for r, (k, levels, label) in enumerate(rows):
                ax = axs[r, c]
                im = ax.pcolormesh(N, T, np.ma.masked_invalid(np.asarray(d[k], float)),
                                   shading="nearest", **_bands(levels))
                ax.plot(*env, color=INK, linewidth=1.1, linestyle="-")
                ax.set_xlim(0, max(np.nanmax(N), np.nanmax(env[0])))
                ax.set_ylim(0, 1.06 * max(np.nanmax(T), np.nanmax(env[1])))
                ax.xaxis.set_major_locator(MaxNLocator(3))
                ax.tick_params(labelsize=7)
                if r == 0:
                    ax.set_title(title, fontsize=7.5)
                else:
                    ax.set_xlabel("speed (rpm)")
                if c == 0:
                    ax.set_ylabel("torque (N m)")
                if c == len(designs) - 1:
                    _band_bar(fig, im, axs[r, :], levels, label, shrink=0.9, aspect=12, pad=0.02)
        plt.show()


ERR_LEVELS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.4)


def ensemble_maps(designs, err_levels=ERR_LEVELS):
    """An ensemble's maps of a few designs in rpm and N m, one row per design: the mean of the
    members (left, on the banded efficiency scale), their spread sigma (middle) and the absolute
    error of the mean (right), sigma and the error on one banded scale so that the two compare
    directly. designs: one (label, N_rpm, T_Nm, mean, sigma, error, envelope) per row; N_rpm and
    T_Nm give the position of every cell (2-D, as when a normalised map is put back on its
    design's envelope), the maps are NaN in empty cells, envelope is (speeds, torques)."""
    cols = ((3, ETA_LEVELS, "Predicted efficiency\n(mean of the five)"),
            (4, err_levels, "Spread σ\nof the five"),
            (5, err_levels, "Error of the mean\n|η − η̂|"))
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(len(designs), 3, figsize=(WIDTH, 1.75 * len(designs) + 0.9),
                                squeeze=False, sharex=True, sharey="row")
        for r, d in enumerate(designs):
            label, N, T, env = d[0], d[1], d[2], d[6]
            for c, (k, levels, title) in enumerate(cols):
                ax = axs[r, c]
                im = ax.pcolormesh(N, T, np.ma.masked_invalid(np.asarray(d[k], float)),
                                   shading="nearest", **_bands(levels, white_first=c > 0))
                ax.plot(*env, color=INK, linewidth=1.0, linestyle="-")
                ax.set_xlim(0, max(np.nanmax(N), np.nanmax(env[0])))
                ax.set_ylim(0, 1.08 * max(np.nanmax(T), np.nanmax(env[1])))
                ax.xaxis.set_major_locator(MaxNLocator(3))
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.tick_params(labelsize=7)
                if r == 0:
                    ax.set_title(title, fontsize=7.5)
                if r == len(designs) - 1:
                    ax.set_xlabel("speed (rpm)")
                if c == 0:
                    ax.set_ylabel(f"{label}\ntorque (N m)", fontsize=7.5)
                if r == len(designs) - 1 and c < 2:
                    if c == 0:
                        _band_bar(fig, im, axs[:, 0], levels, "efficiency", orientation="horizontal",
                                  shrink=0.95, aspect=12, pad=0.07)
                    else:
                        _band_bar(fig, im, axs[:, 1:], levels, "σ and |error| (one scale)",
                                  orientation="horizontal", shrink=0.9, aspect=25, pad=0.07)
        plt.show()


# ----------------------------------------------------------------- Figure 12
_SHARE_LEVELS = (0.0, 1e-9, 0.05, 0.1, 0.25, 0.5, 1.0 + 1e-9)


def empty_cells(samples, dips=None, zero_current=None):
    """Where the normalised maps are empty: for each sample, the share of its designs with an
    empty cell at each position (white: never empty). samples: {name: eta_grids}, arrays
    (designs x torques x speeds) with NaN in empty cells; dips: {name: speeds N/N_max} of the
    cells that dip near the top of a map, marked by ticks above the panel; zero_current:
    {name: (N/N_max, T/T_env)} of points solved at zero current, drawn as circles."""
    scale = _bands(_SHARE_LEVELS, white_first=True)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axs = plt.subplots(1, len(samples), figsize=(WIDTH, 2.75), sharey=True)
        handles = {}
        for ax, (name, grids) in zip(axs, samples.items()):
            share = np.isnan(np.asarray(grids, float)).mean(axis=0)
            im = _norm_map(ax, share, scale)
            ax.set_title(f"{name}, {len(grids):,} designs", fontsize=7.5, pad=16)
            ax.set_xlabel(_NORM_X)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(True)
            if dips is not None and name in dips and len(dips[name]):
                xs = np.unique(np.round(np.asarray(dips[name], float), 6))
                handles["dips"] = ax.vlines(xs, 1.035, 1.085, color=COLORS[1], linewidth=1.0,
                                            transform=ax.get_xaxis_transform(), clip_on=False,
                                            label="columns with a dip near the top")
            if zero_current is not None and name in zero_current:
                n_, t_ = zero_current[name]
                handles["zero"] = ax.scatter(n_, t_, s=16, facecolors="none", edgecolors=COLORS[2],
                                             linewidths=1.0, clip_on=False, zorder=3,
                                             label="points solved at zero current")
            ax.set_ylim(-0.07, 1 + 0.5 / (share.shape[0] - 1))
        axs[0].set_ylabel(_NORM_Y)
        cb = fig.colorbar(im, ax=axs, shrink=0.9, aspect=22, pad=0.02)
        cb.set_ticks([5e-10] + list(_SHARE_LEVELS[2:-1]) + [1.0],
                     labels=["none"] + [f"{100 * v:g}%" for v in _SHARE_LEVELS[2:-1]] + ["all"])
        cb.ax.tick_params(labelsize=6.5, length=2)
        cb.set_label("share of designs with the cell empty", fontsize=7.5)
        if handles:
            fig.legend(handles=list(handles.values()), loc="outside lower center", ncols=len(handles),
                       fontsize=7)
        plt.show()


# ---------------------------------------------------------------------------
# Section 2.7 (2026-11-07): uncertainty maps of the U-Net
# ---------------------------------------------------------------------------

def _window_pixels(shape, extent, window):
    """Boolean mask of the pixels of an (H, W) map drawn with `extent` whose centres lie in `window`."""
    if window is None:
        return np.ones(shape, dtype=bool)
    h, w = shape
    x0, x1, y0, y1 = extent if extent is not None else (0, w, 0, h)
    xs = x0 + (np.arange(w) + 0.5) * (x1 - x0) / w
    ys = y0 + (np.arange(h) + 0.5) * (y1 - y0) / h
    return np.outer((ys >= window[2]) & (ys <= window[3]), (xs >= window[0]) & (xs <= window[1]))


def uncertainty_map(reference, prediction, sigma, unit="", extent=None, window=None, zoom=None):
    """The error of one predicted field map beside its uncertainty: |prediction - reference|,
    the predicted standard deviation sigma, and sigma again inside `zoom` (xmin, xmax, ymin,
    ymax), which is outlined on the sigma panel. Each panel has its own colour scale, from zero
    to the largest value on show. extent and window as in field_maps; without zoom the third
    panel is left out."""
    err = np.abs(np.asarray(prediction, dtype=float) - np.asarray(reference, dtype=float))
    sigma = np.asarray(sigma, dtype=float)
    panels = [(err, "Absolute error", window), (sigma, "Predicted σ", window)]
    if zoom is not None:
        panels.append((sigma, "Predicted σ, zoomed", zoom))
    u = f" [{unit}]" if unit else ""
    axis = "mm" if extent is not None else "px"
    with plt.rc_context({**STYLE, "axes.grid": False}):
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(WIDTH, WIDTH / n + 1.0), squeeze=False)
        for i, (ax, (m, name, win)) in enumerate(zip(axes[0], panels)):
            top = float(m[_window_pixels(m.shape, extent, win)].max())
            im = ax.imshow(m, origin="lower", extent=extent, interpolation="nearest",
                           cmap=SEQUENTIAL, vmin=0, vmax=top)
            if win is not None:
                ax.set_xlim(win[0], win[1])
                ax.set_ylim(win[2], win[3])
            if zoom is not None and i == 1:
                ax.add_patch(Rectangle((zoom[0], zoom[2]), zoom[1] - zoom[0], zoom[3] - zoom[2],
                                       fill=False, edgecolor=COLORS[1], linewidth=1.0))
            ax.set_title(name)
            ax.set_xlabel(f"$x$ [{axis}]")
            if i == 0:
                ax.set_ylabel(f"$y$ [{axis}]")
            fig.colorbar(im, ax=ax, location="bottom", label=("Error" if i == 0 else "σ") + u)
        plt.show()
