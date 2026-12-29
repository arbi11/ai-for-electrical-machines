"""Motor field maps on a pixel grid, taken from FEMM's own triangles.

Usage:  python regrid_elements.py <motor_cnn_dataset.pkl> <out folder> [first] [count]

FEMM's first-order solution has one flux density per triangle: with the vector potential A at the
three nodes, B = (dA/dy, -dA/dx) is constant inside the triangle. C2/grid_cache.py instead
interpolates values that femm_solver.py read at the nodes; at an iron surface such a node carries
the iron's field into the neighbouring air, which is harmless for the coil (no iron) but smears the
motor's field at every iron surface. Here:

  B     the triangle values are averaged at each node over the triangles of ONE material (weighted
        by area), and a pixel takes the value interpolated inside the triangle that contains its
        centre, from that triangle's own material. The field is then smooth inside a material and
        jumps at its surface, at the same pixel where the material map changes.
  mask  the material of the triangle that contains the pixel centre (as grid_cache.py does).
  J     the source current density is uniform in a slot: every copper triangle takes the median of
        the values FEMM returned at the nodes inside its slot (nodes of copper triangles only).

Writes B.npy (float32, tesla), J.npy (float32, FEMM's unit: MA/m^2 = A/mm^2), mask.npy (uint8:
0 air, 1 iron, 2 copper, 3 magnet), each (n, 256, 256), and samples.json. Reads the dataset only.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from matplotlib.tri import Triangulation

RES, BOUNDS, NUM_SLOTS = 256, (-112.0, 112.0, -112.0, 112.0), 12
COPPER, N_MAT = 2, 4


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


def element_j(xy_mm, tri, mat, j_node):
    """Source current density of every triangle: the slot's value in copper, 0 elsewhere.
    Also returns the largest spread of the nodal values inside one slot and the share of the
    slots' inner nodes whose value differs from the slot's value by more than 1 %."""
    je, cu = np.zeros(len(tri)), mat == COPPER
    if not cu.any():
        return je, 0.0, 0.0
    other = np.zeros(len(xy_mm), bool)
    other[tri[~cu].ravel()] = True
    inner = np.zeros(len(xy_mm), bool)
    inner[tri[cu].ravel()] = True
    inner &= ~other                                         # nodes that touch copper triangles only
    pitch = 360.0 / NUM_SLOTS
    slot_of = lambda q: np.round(np.degrees(np.arctan2(q[:, 1], q[:, 0])) / pitch).astype(int) % NUM_SLOTS
    tri_slot, node_slot = slot_of(xy_mm[tri].mean(1)), slot_of(xy_mm)
    spread, n_off, n_in = 0.0, 0, 0
    for k in range(NUM_SLOTS):
        here = cu & (tri_slot == k)
        if not here.any():
            continue
        vals = j_node[inner & (node_slot == k)]
        if len(vals) == 0:                                  # no inner node: the slot's largest nodal value
            nodes = np.unique(tri[here])
            vals = j_node[nodes][np.argsort(np.abs(j_node[nodes]))[-1:]]
        je[here] = np.median(vals)
        spread = max(spread, float(np.ptp(vals)))
        n_off += int((np.abs(vals - je[here][0]) > 0.01 * max(abs(je[here][0]), 1e-12)).sum())
        n_in += len(vals)
    return je, spread, n_off / max(n_in, 1)


def grid_sample(s, xx, yy):
    m = s["mesh_data"]
    xy, tri = np.asarray(m.node_coords, float), np.asarray(m.elements, int)
    mat = np.asarray(m.element_materials).astype(int)
    names = list(m.field_names)
    bx, by, area = element_b(xy, tri, np.asarray(m.node_fields[:, names.index("A")], float))
    bn = nodal_b(len(xy), tri, mat, bx, by, area)
    je, spread, j_off = element_j(xy, tri, mat, np.asarray(m.node_fields[:, names.index("source_current_density")], float))
    t = np.asarray(Triangulation(xy[:, 0], xy[:, 1], tri).get_trifinder()(xx, yy))
    inside = t >= 0
    te = np.where(inside, t, 0)
    p1, p2, p3 = (xy[tri[te, i]] for i in range(3))         # (res, res, 2) each
    e1, e2, d = p2 - p1, p3 - p1, np.stack([xx, yy], -1) - p1
    det = e1[..., 0] * e2[..., 1] - e2[..., 0] * e1[..., 1]
    w2 = (d[..., 0] * e2[..., 1] - e2[..., 0] * d[..., 1]) / det
    w3 = (e1[..., 0] * d[..., 1] - d[..., 0] * e1[..., 1]) / det
    w = np.stack([1.0 - w2 - w3, w2, w3], -1)               # barycentric weights of the pixel centre
    vec = sum(w[..., i, None] * bn[mat[te], tri[te, i]] for i in range(3))
    b_smooth = np.where(inside, np.hypot(vec[..., 0], vec[..., 1]), 0.0)
    b_raw = np.where(inside, np.hypot(bx, by)[te], 0.0)     # the unsmoothed triangle value, for the record
    facet = float(((b_smooth - b_raw) ** 2).sum() / (b_raw ** 2).sum())
    pick = lambda v, dtype: np.where(inside, v[te], 0).astype(dtype)
    return (b_smooth.astype(np.float32), pick(je, np.float32), pick(mat, np.uint8),
            {"B_max_triangles_T": float(np.hypot(bx, by).max()), "J_spread_in_a_slot": spread,
             "J_inner_nodes_off_share": j_off, "nmse_smoothed_vs_triangle_values": facet,
             "pixels_outside_mesh": int((~inside).sum())})


class _Mesh:
    """Stands in for femm_solver.FEMMMeshData when the dataset is read: only its arrays are needed,
    so the FEMM binding that femm_solver imports is not loaded."""


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("femm_solver", "FEMMMeshData"):
            return _Mesh
        return super().find_class(module, name)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    with open(src, "rb") as f:
        data = _Reader(f).load()
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    count = int(sys.argv[4]) if len(sys.argv) > 4 else len(data) - first
    data = data[first:first + count]
    out.mkdir(parents=True, exist_ok=True)
    xs = np.linspace(BOUNDS[0], BOUNDS[1], RES)
    xx, yy = np.meshgrid(xs, xs)
    n = len(data)
    B = np.lib.format.open_memmap(out / "B.npy", "w+", np.float32, (n, RES, RES))
    J = np.lib.format.open_memmap(out / "J.npy", "w+", np.float32, (n, RES, RES))
    M = np.lib.format.open_memmap(out / "mask.npy", "w+", np.uint8, (n, RES, RES))
    rows, t0 = [], time.time()
    for i, s in enumerate(data):
        B[i], J[i], M[i], info = grid_sample(s, xx, yy)
        rows.append({"sample_id": int(s.get("sample_id", first + i)), "design_id": int(s["design_id"]),
                     "point": int(s["point"]), "i_d_A": float(s["excitation"]["i_d_A"]),
                     "i_q_A": float(s["excitation"]["i_q_A"]),
                     "R_stator_bore": float(s["parameters"]["R_stator_bore"]),
                     "R_stator_outer": float(s["parameters"]["R_stator_outer"]),
                     "nodes": int(s["mesh_data"].num_nodes), "B_max_grid_T": float(B[i].max()), **info})
        if (i + 1) % 100 == 0 or i + 1 == n:
            print(f"{i + 1} of {n} maps, {time.time() - t0:.0f} s", flush=True)
    for a in (B, J, M):
        a.flush()
    worst = lambda k: float(max(r[k] for r in rows))
    meta = {"source": str(src), "n": n, "resolution": RES, "bounds_mm": list(BOUNDS),
            "method": "B: triangle values from the nodal vector potential, averaged at the nodes within "
                      "each material, interpolated in the triangle that contains the pixel centre; "
                      "mask and J: values of that triangle (J constant per slot)",
            "J_unit": "MA/m^2", "largest_J_spread_inside_a_slot": worst("J_spread_in_a_slot"),
            "largest_share_of_inner_slot_nodes_off_the_slot_value": worst("J_inner_nodes_off_share"),
            "mean_nmse_smoothed_vs_triangle_values": float(np.mean([r["nmse_smoothed_vs_triangle_values"] for r in rows])),
            "largest_B_on_the_grid_T": worst("B_max_grid_T"), "largest_B_of_a_triangle_T": worst("B_max_triangles_T"),
            "pixels_outside_mesh": int(sum(r["pixels_outside_mesh"] for r in rows)),
            "seconds": round(time.time() - t0, 1), "samples": rows}
    (out / "samples.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {n} maps in {meta['seconds']:.0f} s; largest J spread inside a slot "
          f"{meta['largest_J_spread_inside_a_slot']:.3g}; largest |B| on the grid "
          f"{meta['largest_B_on_the_grid_T']:.3f} T (triangles {meta['largest_B_of_a_triangle_T']:.3f} T); "
          f"smoothed against triangle values: NMSE {100 * meta['mean_nmse_smoothed_vs_triangle_values']:.2f}%; "
          f"pixels outside the mesh: {meta['pixels_outside_mesh']}")


if __name__ == "__main__":
    main()
