"""Motor field maps of one pole on a pixel grid, taken from FEMM's own triangles.

Usage:  python regrid_elements.py <folder with design_*.npz> <out folder> [workers]

Reads the files of generate_motor_field_maps.py. FEMM's first-order solution has one flux density
per triangle: with the vector potential A at the three nodes, B = (dA/dy, -dA/dx) is constant inside
the triangle. A node on an iron surface has the iron on one side and air on the other, so averaging
at the nodes over all triangles would carry the iron's field into the air beside it. Here:

  B     the triangle values are averaged at each node over the triangles of ONE material (weighted
        by area), and a pixel takes the value interpolated inside the triangle that contains its
        centre, from that triangle's own material. The field is then smooth inside a material and
        jumps at its surface, at the same pixel where the material map changes.
  mask  the material of the triangle that contains the pixel centre.
  J     the source current density of that triangle, which is uniform in a slot.

The whole motor is solved, and the grid holds one of its four poles: |B| repeats from pole to pole. The
picture is turned so that the pole's magnet lies across the diagonal and the two straight edges, x = 0 and
y = 0, are the lines between this pole and its neighbours.

Pixels outside the stator's outer surface, where FEMM's model ends, are 0 in all three. Writes B.npy
(float32, tesla), J.npy (float32, FEMM's unit: MA/m^2 = A/mm^2), mask.npy (uint8: 0 air, 1 iron,
2 copper, 3 magnet), each (n, 256, 256), and samples.json. The maps are in the order of the designs,
and within a design in the order of its currents.
"""
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from matplotlib.tri import Triangulation

RES, BOUNDS = 256, (0.0, 96.0, 0.0, 96.0)                  # mm; the stator's outer radius is 91.5 mm
TURN = np.radians(7.5)                                      # the pole's axis is at 52.5 degrees in FEMM's model, 45 here
N_MAT = 4
AIR_GAP, R_ROTOR = 4, 6                                     # their places among the twelve dimensions of a design


def element_b(xy_mm, tri, a):
    """(Bx, By) [T] and area [mm^2] of every triangle from the nodal vector potential [Wb/m]."""
    p, v = 1e-3 * xy_mm[tri], a[tri]                        # metres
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


def pixel_centres(start=BOUNDS[0]):
    """Coordinates of the pixel centres [mm], 0.375 mm apart: 256 for one pole, 512 from start = -96 mm for the whole motor."""
    step = (BOUNDS[1] - BOUNDS[0]) / RES
    return np.arange(start + step / 2, BOUNDS[1], step)


def whole_motor(pole):
    """The map of the whole motor (..., 512, 512) from that of one pole (..., 256, 256), turned by 90, 180 and 270 degrees."""
    q = [np.rot90(pole, -k, axes=(-2, -1)) for k in range(4)]                   # counter-clockwise with y upwards
    return np.concatenate([np.concatenate([q[2], q[3]], -1), np.concatenate([q[1], q[0]], -1)], -2)


def grid_design(path, start=BOUNDS[0]):
    """All maps of one design: B, J (points, res, res), mask (res, res) and one row per map. start = -96: the whole motor."""
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    xy, tri, mat = d["xy"], d["tri"].astype(int), d["mat"].astype(int)
    x, y = np.meshgrid(pixel_centres(start), pixel_centres(start))
    xx, yy = x * np.cos(TURN) - y * np.sin(TURN), x * np.sin(TURN) + y * np.cos(TURN)    # the same points in FEMM's model
    t = np.asarray(Triangulation(xy[:, 0], xy[:, 1], tri).get_trifinder()(xx, yy))
    inside = t >= 0
    te = np.where(inside, t, 0)
    p1, p2, p3 = (xy[tri[te, i]] for i in range(3))         # (res, res, 2) each
    e1, e2, q = p2 - p1, p3 - p1, np.stack([xx, yy], -1) - p1
    det = e1[..., 0] * e2[..., 1] - e2[..., 0] * e1[..., 1]
    w2 = (q[..., 0] * e2[..., 1] - e2[..., 0] * q[..., 1]) / det
    w3 = (e1[..., 0] * q[..., 1] - q[..., 0] * e1[..., 1]) / det
    w = np.stack([1.0 - w2 - w3, w2, w3], -1)               # barycentric weights of the pixel centre
    design = int(re.search(r"design_(\d+)", Path(path).name).group(1))
    B, J, rows = [], [], []
    for k, (i_d, i_q) in enumerate(d["currents"]):
        bx, by, area = element_b(xy, tri, d["A"][k])
        bn = nodal_b(len(xy), tri, mat, bx, by, area)
        vec = sum(w[..., i, None] * bn[mat[te], tri[te, i]] for i in range(3))
        b_smooth = np.where(inside, np.hypot(vec[..., 0], vec[..., 1]), 0.0)
        b_raw = np.where(inside, np.hypot(bx, by)[te], 0.0)  # the unsmoothed triangle value, for the record
        B.append(b_smooth.astype(np.float32))
        J.append(np.where(inside, d["J"][k][te], 0).astype(np.float32))
        rows.append({"design_id": design, "point": k, "i_d_A": float(i_d), "i_q_A": float(i_q),
                     "R_rotor_mm": float(d["params"][R_ROTOR]), "air_gap_mm": float(d["params"][AIR_GAP]),
                     "nodes": len(xy), "triangles": len(tri), "solve_s": float(d["solve_s"][k]),
                     "B_max_grid_T": float(b_smooth.max()), "B_max_triangles_T": float(np.hypot(bx, by).max()),
                     "nmse_smoothed_vs_triangle_values": float(((b_smooth - b_raw) ** 2).sum() / (b_raw ** 2).sum()),
                     "pixels_outside_mesh": int((~inside).sum())})
    return np.array(B), np.array(J), np.where(inside, mat[te], 0).astype(np.uint8), rows, d["params"]


def main():
    files, out = sorted(Path(sys.argv[1]).glob("design_*.npz")), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out.mkdir(parents=True, exist_ok=True)
    with np.load(files[0]) as z:
        points = len(z["currents"])
    n, rows, params, t0 = len(files) * points, [], [], time.time()
    B = np.lib.format.open_memmap(out / "B.npy", "w+", np.float32, (n, RES, RES))
    J = np.lib.format.open_memmap(out / "J.npy", "w+", np.float32, (n, RES, RES))
    M = np.lib.format.open_memmap(out / "mask.npy", "w+", np.uint8, (n, RES, RES))
    with Pool(workers) as pool:
        for i, (b, j, m, r, p) in enumerate(pool.imap(grid_design, files)):
            here = slice(i * points, (i + 1) * points)
            B[here], J[here], M[here] = b, j, m
            rows += r
            params.append(p.tolist())
            if (i + 1) % 100 == 0 or i + 1 == len(files):
                print(f"{(i + 1) * points} of {n} maps, {time.time() - t0:.0f} s", flush=True)
    for a in (B, J, M):
        a.flush()
    worst = lambda k: float(max(r[k] for r in rows))
    meta = {"source": str(sys.argv[1]), "n": n, "designs": len(files), "resolution": RES, "bounds_mm": list(BOUNDS), "turn_deg": 7.5,
            "method": "B: triangle values from the nodal vector potential, averaged at the nodes within "
                      "each material, interpolated in the triangle that contains the pixel centre; "
                      "mask and J: values of that triangle",
            "J_unit": "MA/m^2",
            "mean_nmse_smoothed_vs_triangle_values": float(np.mean([r["nmse_smoothed_vs_triangle_values"] for r in rows])),
            "largest_B_on_the_grid_T": worst("B_max_grid_T"), "largest_B_of_a_triangle_T": worst("B_max_triangles_T"),
            "nodes_min_median_max": [float(np.quantile([r["nodes"] for r in rows], q)) for q in (0, 0.5, 1)],
            "mean_solve_s": float(np.mean([r["solve_s"] for r in rows])),
            "seconds": round(time.time() - t0, 1), "design_params": params, "samples": rows}
    (out / "samples.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {n} maps in {meta['seconds']:.0f} s; largest |B| on the grid "
          f"{meta['largest_B_on_the_grid_T']:.3f} T (triangles {meta['largest_B_of_a_triangle_T']:.3f} T); "
          f"smoothed against triangle values: NMSE {100 * meta['mean_nmse_smoothed_vs_triangle_values']:.2f}%")


if __name__ == "__main__":
    main()
