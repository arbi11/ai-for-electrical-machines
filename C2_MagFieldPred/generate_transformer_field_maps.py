"""Field maps of the Section 2.6 transformer, after the transformer of the earlier study (Fig. Geo_Tf).

The core is a shell-type core of M-19 steel: outer half-width x, outer half-height y, limbs and
yokes w wide, two windows. Each outer limb carries a coil whose two sides are copper bars 2 yc tall,
one in the window and one outside the core, T_BAR thick and GAP from the iron. The left coil has
90 turns at 1 A, the right coil the same turns at 0 A. 2D magnetostatic, planar, depth 2.5 mm, in a
1,000 mm square air box with A = 0 on its edges (as the coil of Section 2.3).

    python generate_transformer_field_maps.py designs <n> <designs.npy>
        n designs from one Latin hypercube sample (seed 42) over the earlier study's ranges
        (x, y 10-190 mm, w 5-150 mm, yc 5-50 mm); points whose coils do not fit are dropped and
        the first n that fit are kept.
    python <book>/_runs/femm_port_fresh.py <port> generate_transformer_field_maps solve <designs.npy> <out> <i,j,...>
        solves the listed rows; row i goes to <out>/design_<i+1:04d>.npz with the arrays of
        C2/generate_motor_field_maps.py: xy [mm], tri, mat (0 air, 1 iron, 2 copper), A [Wb/m]
        (1, nodes), J [A/mm^2] (1, triangles), currents [A] (1, 2) = (left, right),
        params (4,) = (x, y, w, yc) [mm], solve_s (1,). A design whose file exists is skipped.
"""
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

RANGES = {"x": (10.0, 190.0), "y": (10.0, 190.0), "w": (5.0, 150.0), "yc": (5.0, 50.0)}   # mm
T_BAR, GAP, FREE = 5.0, 1.0, 2.0          # coil side thickness, clearance to the iron, free window left [mm]
MESH_IRON, MESH_COPPER, MESH_WINDOW = 2.0, 1.0, 2.0   # largest triangle side [mm]; the outer air is meshed by FEMM
TURNS, I_LEFT, I_RIGHT, DEPTH, BOX = 90, 1.0, 0.0, 2.5, 500.0
AIR, IRON, COPPER = 0, 1, 2
MATERIALS = {"Air": AIR, "M-19 Steel": IRON, "M-19 14 mil": IRON, "Copper": COPPER}
log = logging.getLogger("transformer_fields")


def fits(x, y, w, yc):
    """The window holds a coil side with GAP on both sides and FREE mm to spare; the coil is
    shorter than the window by GAP at each end."""
    return (x - 1.5 * w >= T_BAR + 2 * GAP + FREE) and (y - w >= yc + GAP)


def make_designs(n, seed=42, pool=20000):
    from scipy.stats import qmc
    lo, hi = (np.array([RANGES[k][i] for k in RANGES]) for i in (0, 1))
    p = lo + (hi - lo) * qmc.LatinHypercube(d=4, seed=seed).random(pool)
    ok = np.array([fits(*row) for row in p])
    if ok.sum() < n:
        raise ValueError(f"only {ok.sum()} of {pool} points fit")
    print(f"{ok.sum()} of {pool} points fit ({100 * ok.mean():.1f} %); the first {n} are kept")
    return p[ok][:n]


def rect(femm, x0, y0, x1, y1):
    femm.mi_drawrectangle(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def label(femm, px, py, material, circuit="<None>", turns=0, mesh=None):
    femm.mi_addblocklabel(px, py)
    femm.mi_selectlabel(px, py)
    femm.mi_setblockprop(material, mesh is None, mesh or 0, circuit, 0, 0, turns)
    femm.mi_clearselected()


def build(femm, x, y, w, yc, path):
    femm.newdocument(0)
    femm.mi_probdef(0, "millimeters", "planar", 1e-8, DEPTH, 30)
    for m in ("Air", "M-19 Steel", "Copper"):
        femm.mi_getmaterial(m)
    femm.mi_addcircprop("left", I_LEFT, 1)
    femm.mi_addcircprop("right", I_RIGHT, 1)
    rect(femm, -BOX, -BOX, BOX, BOX)
    femm.mi_addboundprop("A=0", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    for sx, sy in ((-BOX, 0), (BOX, 0), (0, -BOX), (0, BOX)):
        femm.mi_selectsegment(sx, sy)
    femm.mi_setsegmentprop("A=0", 0, 1, 0, 0)
    femm.mi_clearselected()
    rect(femm, -x, -y, x, y)                                     # core outline
    for s in (-1, 1):
        rect(femm, s * w / 2, -(y - w), s * (x - w), y - w)      # window
        inner = s * (x - w - GAP - T_BAR / 2)                    # centre of the coil side in the window
        outer = s * (x + GAP + T_BAR / 2)                        # centre of the coil side outside the core
        for cx in (inner, outer):
            rect(femm, cx - T_BAR / 2, -yc, cx + T_BAR / 2, yc)
        circuit = "left" if s < 0 else "right"
        label(femm, inner, 0, "Copper", circuit, TURNS, MESH_COPPER)
        label(femm, outer, 0, "Copper", circuit, -TURNS, MESH_COPPER)
        label(femm, s * (w / 2 + (x - 1.5 * w - GAP - T_BAR) / 2), 0, "Air", mesh=MESH_WINDOW)   # free part of the window
    label(femm, 0, 0, "M-19 Steel", mesh=min(MESH_IRON, w / 4))  # centre limb, joined to the whole core
    label(femm, 0.9 * BOX, 0.9 * BOX, "Air")
    femm.mi_saveas(str(path))


def read_solution(path, materials):
    """Nodes, vector potential, triangles, material and source current density of a .ans file
    (the reader of C2/generate_motor_field_maps.py)."""
    lines = Path(path).read_text().splitlines()
    names = [ln.split("=", 1)[1].strip().strip('"') for ln in lines if ln.lstrip().startswith("<BlockName>")]
    k = next(i for i, ln in enumerate(lines) if ln.startswith("[NumBlockLabels]"))
    n_labels = int(lines[k].split("=")[1])
    label_mat = np.array([materials[names[int(ln.split()[2]) - 1]] for ln in lines[k + 1:k + 1 + n_labels]], np.uint8)
    k = lines.index("[Solution]") + 1
    n = int(lines[k])
    nodes = np.array([ln.split()[:3] for ln in lines[k + 1:k + 1 + n]], float)
    k += 1 + n
    n = int(lines[k])
    tri = np.array([ln.split()[:4] for ln in lines[k + 1:k + 1 + n]], np.int32)
    k += 1 + n
    n = int(lines[k])
    case_j = np.array([ln.split()[:2] for ln in lines[k + 1:k + 1 + n]], float)
    if n != n_labels or not (case_j[:, 0] == 1).all():
        raise ValueError(f"{path}: unexpected label table ({n} lines for {n_labels} labels)")
    return nodes[:, :2], nodes[:, 2], tri[:, :3], label_mat[tri[:, 3]], case_j[tri[:, 3], 1]


def solve_design(femm, params, work):
    x, y, w, yc = (float(v) for v in params)
    if not fits(x, y, w, yc):
        raise ValueError(f"coils do not fit: {params}")
    build(femm, x, y, w, yc, work / "transformer.fem")
    t = time.time()
    femm.mi_analyze(1)
    solve_s = time.time() - t
    xy, a, tri, mat, j = read_solution(work / "transformer.ans", MATERIALS)
    femm.mi_close()
    return dict(xy=xy, tri=tri, mat=mat, A=a[None], J=j[None].astype(np.float32),
                currents=np.array([[I_LEFT, I_RIGHT]]), params=np.asarray(params, float),
                solve_s=np.array([solve_s]))


def main():
    if sys.argv[1] == "designs":
        np.save(sys.argv[3], make_designs(int(sys.argv[2])))
        return
    import femm
    designs, out, ids = np.load(sys.argv[2]), Path(sys.argv[3]), [int(v) for v in sys.argv[4].split(",")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out.mkdir(parents=True, exist_ok=True)
    femm.openfemm(1)
    for i in ids:
        name = f"design_{i + 1:04d}"
        if (out / f"{name}.npz").exists():
            print(f"RESULT {name} done before, skipped", flush=True)
            continue
        t = time.time()
        try:
            with tempfile.TemporaryDirectory(prefix=name) as work:
                fields = solve_design(femm, designs[i], Path(work))
            with open(out / f"{name}.tmp", "wb") as f:
                np.savez_compressed(f, **fields)
            os.replace(out / f"{name}.tmp", out / f"{name}.npz")
            log.info("%s: %d nodes, solve %.2f s, |J| %.3f A/mm^2", name, len(fields["xy"]),
                     fields["solve_s"][0], np.abs(fields["J"]).max())
            status = "ok"
        except Exception:
            log.exception("%s failed", name)
            status = "FAILED"
        print(f"RESULT {name} {status} {time.time() - t:.1f} s", flush=True)
    try:
        femm.closefemm()
    except Exception:
        log.exception("closefemm failed")


if __name__ == "__main__":
    main()
