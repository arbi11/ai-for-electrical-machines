"""Transformer field maps of Section 2.6 on a 256 x 256 pixel grid, from FEMM's own triangles.

Usage:  GRID_RES=512 python grid_transformer.py <folder with design_*.npz> <out folder> [workers]

The same gridding as the motor maps of C2/regrid_elements.py: B is constant in each first-order
triangle; it is averaged at the nodes over the triangles of one material (area-weighted) and a
pixel takes the value interpolated inside the triangle that holds its centre, from that triangle's
material, so the field jumps at an iron surface at the pixel where the material changes. mask is
the material of that triangle (0 air, 1 iron, 2 copper) and J its source current density.
The grid covers +-200 mm (GRID_RES pixels a side, 256 if unset: 1.5625 mm; 512: 0.78125 mm), which holds every core with its coils; FEMM's
air box reaches +-500 mm. Writes B.npy (float32, T), J.npy (float32, A/mm^2), mask.npy (uint8),
each (n, GRID_RES, GRID_RES), and samples.json, in the order of the designs.

The network inputs come from fractional coverage, so that a 1 mm gap or a 5 mm coil side is not rounded to whole
pixels: F.npy (float16, (n, 3, GRID_RES, GRID_RES)) holds the share of iron, copper and magnet in each pixel, from 8 x 8
sub-pixel centres, and JF.npy (float32, A/mm^2) the source current density averaged the same way and then scaled in
each connected copper region so that its ampere-turns equal FEMM's own (sum of J times triangle area).
"""
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from matplotlib.tri import Triangulation
from scipy.ndimage import label

RES, BOUNDS, N_MAT, SUB = int(os.environ.get("GRID_RES", 256)), (-200.0, 200.0, -200.0, 200.0), 3, 8


def element_b(xy_mm, tri, a):
    """(Bx, By) [T] and area [mm^2] of every triangle from the nodal vector potential [Wb/m]."""
    p, v = 1e-3 * xy_mm[tri], a[tri]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
    dadx = ((v[:, 1] - v[:, 0]) * e2[:, 1] - (v[:, 2] - v[:, 0]) * e1[:, 1]) / det
    dady = ((v[:, 2] - v[:, 0]) * e1[:, 0] - (v[:, 1] - v[:, 0]) * e2[:, 0]) / det
    return dady, -dadx, 0.5e6 * np.abs(det)


def nodal_b(n_nodes, tri, mat, bx, by, area):
    """Area-weighted average of the triangle values at each node, separately for each material."""
    out = np.zeros((N_MAT, n_nodes, 2))
    for k in range(N_MAT):
        sel = mat == k
        if not sel.any():
            continue
        w = np.zeros(n_nodes)
        nodes = tri[sel].ravel()
        np.add.at(w, nodes, np.repeat(area[sel], 3))
        for c, comp in enumerate((bx, by)):
            np.add.at(out[k, :, c], nodes, np.repeat(area[sel] * comp[sel], 3))
        out[k, w > 0] /= w[w > 0, None]
    return out


def centres(res):
    c = BOUNDS[0] + (BOUNDS[1] - BOUNDS[0]) / res * (np.arange(res) + 0.5)
    return np.meshgrid(c, c)


def fractional(xy, tri, mat, J, area, finder):
    """Material shares and J from SUB x SUB sub-pixels; J scaled per copper region to FEMM's ampere-turns."""
    xx, yy = centres(RES * SUB)
    t = np.asarray(finder(xx, yy))
    if (t < 0).any():
        raise ValueError(f"{(t < 0).sum()} sub-pixels outside the mesh")
    blk = lambda a: a.reshape(RES, SUB, RES, SUB).mean(axis=(1, 3))
    F = np.stack([blk((mat[t] == k).astype(np.float64)) for k in (1, 2, 3)])
    JF = blk(J[t])
    lab, n = label(F[1] > 0)
    sel = mat == 2
    pix = (BOUNDS[1] - BOUNDS[0]) / RES
    ij = np.clip(((xy[tri[sel]].mean(1) - BOUNDS[0]) / pix).astype(int), 0, RES - 1)
    At = np.bincount(lab[ij[:, 1], ij[:, 0]], weights=J[sel] * area[sel], minlength=n + 1)
    for k in range(1, n + 1):
        grid_at = JF[lab == k].sum() * pix * pix
        if abs(grid_at) > 1e-12:
            JF[lab == k] *= At[k] / grid_at
    return F, JF, At[1:]


def grid_design(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    xy, tri, mat = d["xy"], d["tri"].astype(int), d["mat"].astype(int)
    xx, yy = centres(RES)
    finder = Triangulation(xy[:, 0], xy[:, 1], tri).get_trifinder()
    t = np.asarray(finder(xx, yy))
    if (t < 0).any():
        raise ValueError(f"{path}: {(t < 0).sum()} pixels outside the mesh")
    p1, p2, p3 = (xy[tri[t, i]] for i in range(3))
    e1, e2, q = p2 - p1, p3 - p1, np.stack([xx, yy], -1) - p1
    det = e1[..., 0] * e2[..., 1] - e2[..., 0] * e1[..., 1]
    w2 = (q[..., 0] * e2[..., 1] - e2[..., 0] * q[..., 1]) / det
    w3 = (e1[..., 0] * q[..., 1] - q[..., 0] * e1[..., 1]) / det
    w = np.stack([1.0 - w2 - w3, w2, w3], -1)
    bx, by, area = element_b(xy, tri, d["A"][0])
    bn = nodal_b(len(xy), tri, mat, bx, by, area)
    vec = sum(w[..., i, None] * bn[mat[t], tri[t, i]] for i in range(3))
    b = np.hypot(vec[..., 0], vec[..., 1])
    b_raw = np.hypot(bx, by)[t]
    F, JF, At = fractional(xy, tri, mat, d["J"][0], area, finder)
    pix2 = ((BOUNDS[1] - BOUNDS[0]) / RES) ** 2
    x, y, wl, yc = (float(v) for v in d["params"])
    row = {"design_id": int(re.search(r"design_(\d+)", Path(path).name).group(1)),
           "x_mm": x, "y_mm": y, "w_mm": wl, "yc_mm": yc, "I_left_A": float(d["currents"][0][0]),
           "nodes": len(xy), "triangles": len(tri), "solve_s": float(d["solve_s"][0]),
           "B_max_grid_T": float(b.max()), "B_max_triangles_T": float(np.hypot(bx, by).max()),
           "nmse_smoothed_vs_triangle_values": float(((b - b_raw) ** 2).sum() / (b_raw ** 2).sum()),
           "iron_pixels": int((mat[t] == 1).sum()), "copper_pixels": int((mat[t] == 2).sum()),
           "ampere_turns_femm": [round(float(a), 6) for a in At],
           "ampere_turns_grid_centres": float(np.abs(d["J"][0][t]).sum() * pix2 / 2),
           "ampere_turns_grid_fractional": float(np.abs(JF).sum() * pix2 / 2)}
    return b.astype(np.float32), d["J"][0][t].astype(np.float32), mat[t].astype(np.uint8), F.astype(np.float16), \
        JF.astype(np.float32), row


def main():
    files, out = sorted(Path(sys.argv[1]).glob("design_*.npz")), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out.mkdir(parents=True, exist_ok=True)
    n, rows, t0 = len(files), [], time.time()
    B = np.lib.format.open_memmap(out / "B.npy", "w+", np.float32, (n, RES, RES))
    J = np.lib.format.open_memmap(out / "J.npy", "w+", np.float32, (n, RES, RES))
    M = np.lib.format.open_memmap(out / "mask.npy", "w+", np.uint8, (n, RES, RES))
    F = np.lib.format.open_memmap(out / "F.npy", "w+", np.float16, (n, 3, RES, RES))
    JF = np.lib.format.open_memmap(out / "JF.npy", "w+", np.float32, (n, RES, RES))
    with Pool(workers) as pool:
        for i, (b, j, m, f, jf, r) in enumerate(pool.imap(grid_design, files)):
            B[i], J[i], M[i], F[i], JF[i] = b, j, m, f, jf
            rows.append(r)
            if (i + 1) % 25 == 0 or i + 1 == n:
                print(f"{i + 1} of {n} maps, {time.time() - t0:.0f} s", flush=True)
    B.flush(), J.flush(), M.flush(), F.flush(), JF.flush()
    meta = {"resolution": RES, "bounds_mm": list(BOUNDS), "pixel_mm": (BOUNDS[1] - BOUNDS[0]) / RES,
            "labels": {"0": "air", "1": "iron", "2": "copper"}, "B_unit": "T", "J_unit": "A/mm^2",
            "F_channels": ["iron", "copper", "magnet"], "subpixels": SUB,
            "source": "FEMM triangles, smoothed within each material (grid_transformer.py)", "samples": rows}
    (out / "samples.json").write_text(json.dumps(meta, indent=1))
    print(f"{n} maps; designs with copper on the grid: {sum(r['copper_pixels'] > 0 for r in rows)}; "
          f"smallest copper pixels {min(r['copper_pixels'] for r in rows)}")


if __name__ == "__main__":
    main()
