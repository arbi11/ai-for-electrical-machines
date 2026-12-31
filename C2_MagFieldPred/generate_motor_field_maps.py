"""One chunk of the Chapter 2 motor field-map dataset: the listed designs, in one FEMM process.

Usage, from a folder that holds data_gen/ (C3/data_gen):
    python <book>/_runs/femm_port_fresh.py <port> generate_motor_field_maps <designs.npy> <currents.npy> <out> <i,j,...>

Design i is the 24-slot, 4-pole IPM motor with the twelve dimensions of row i of
designs.npy, drawn by data_gen.geometry_ipm24.build_ipm24 with the rotor at its reference angle
(theta_e = 0, d-axis on phase A). It is solved at the currents of row i of currents.npy, shape
(n_designs, n_points, 2), (i_d, i_q) in peak amperes. After each solve the whole solution is read
from FEMM's solution file (.ans): the nodes with their vector potential, and the triangles with the
block label each belongs to. The label gives the triangle's material (0 air, 1 iron, 2 copper,
3 magnet, as in grid_cache.py) and its source current density.

Row i goes to <out>/design_<i+1:04d>.npz:
    xy [mm] (nodes, 2), tri (triangles, 3), mat (triangles,), A [Wb/m] (points, nodes),
    J [MA/m^2 = A/mm^2] (points, triangles), currents [A] (points, 2), params (12,), solve_s (points,)
The solutions of a design share one mesh. A design whose file exists is skipped, so a stopped run
resumes.
"""
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import femm
import numpy as np

from data_gen.config import ipm24_config
from data_gen.design_space import geometry_from_params_ipm24, is_feasible_ipm24
from data_gen.dq_excitation import inverse_park, validate_sum_zero
from data_gen.geometry_ipm24 import build_ipm24

AIR, IRON, COPPER, MAGNET = 0, 1, 2, 3
log = logging.getLogger("motor_field_maps")


def read_solution(path, materials):
    """Nodes, vector potential, triangles, material and source current density of a .ans file.
    `materials` gives the label 0 to 3 of each material name."""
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
    n = int(lines[k])                                    # one line per label: case, then J [MA/m^2]
    case_j = np.array([ln.split()[:2] for ln in lines[k + 1:k + 1 + n]], float)
    if n != n_labels or not (case_j[:, 0] == 1).all():
        raise ValueError(f"{path}: unexpected label table ({n} lines for {n_labels} labels)")
    return nodes[:, :2], nodes[:, 2], tri[:, :3], label_mat[tri[:, 3]], case_j[tri[:, 3], 1]


def solve_design(i, params, currents, work):
    geom = geometry_from_params_ipm24(params)
    ok, why = is_feasible_ipm24(geom)
    if not ok:
        raise ValueError(f"design {i + 1} infeasible: {why}")
    cfg = ipm24_config(geom)
    materials = {"Air": AIR, cfg.mat.stator_steel: IRON, cfg.mat.rotor_steel: IRON,
                 cfg.mat.winding: COPPER, cfg.mat.magnet_name: MAGNET}
    materials["M-19 14 mil"] = IRON                      # the name of M-19 steel in FEMM's Linux library
    build_ipm24(cfg, str(work / "motor.fem"))            # leaves the model open in FEMM
    solution, solved = work / "motor.ans", 0
    mesh, a, j, solve_s = None, [], [], []
    for k, (i_d, i_q) in enumerate(currents):
        phases = inverse_park(float(i_d), float(i_q), 0.0)
        validate_sum_zero(*phases)
        for name, amps in zip(("phase_A", "phase_B", "phase_C"), phases):
            femm.mi_modifycircprop(name, 1, amps)
        t = time.time()
        femm.mi_analyze(1)
        solve_s.append(time.time() - t)
        written = solution.stat().st_mtime_ns
        if written <= solved:
            raise RuntimeError("FEMM wrote no new solution file")
        solved = written
        xy, a_k, tri, mat, j_k = read_solution(solution, materials)
        if mesh is None:
            mesh = xy, tri, mat
        elif not all(np.array_equal(p, q) for p, q in zip(mesh, (xy, tri, mat))):
            raise ValueError("the mesh changed between two solves of one design")
        a.append(a_k)
        j.append(j_k)
        log.info("design %d point %d: i_d %+.1f A, i_q %+.1f A, %d nodes, solve %.2f s",
                 i + 1, k, i_d, i_q, len(xy), solve_s[-1])
    femm.mi_close()
    xy, tri, mat = mesh
    return dict(xy=xy, tri=tri, mat=mat, A=np.array(a), J=np.array(j, np.float32),
                currents=np.asarray(currents), params=np.asarray(params), solve_s=np.array(solve_s))


def main():
    designs, currents = np.load(sys.argv[1]), np.load(sys.argv[2])
    out, ids = Path(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out.mkdir(parents=True, exist_ok=True)
    for i in ids:
        name = f"design_{i + 1:04d}"
        if (out / f"{name}.npz").exists():
            print(f"RESULT {name} done before, skipped", flush=True)
            continue
        t = time.time()
        try:
            with tempfile.TemporaryDirectory(prefix=name) as work:
                fields = solve_design(i, designs[i], currents[i], Path(work))
            with open(out / f"{name}.tmp", "wb") as f:
                np.savez_compressed(f, **fields)
            os.replace(out / f"{name}.tmp", out / f"{name}.npz")       # written last: marks the design done
            status = "ok"
        except Exception:
            log.exception("%s failed", name)
            status = "FAILED"
        print(f"RESULT {name} {status} {time.time() - t:.0f} s", flush=True)
    try:
        femm.closefemm()
    except Exception:
        log.exception("closefemm failed")


if __name__ == "__main__":
    main()
