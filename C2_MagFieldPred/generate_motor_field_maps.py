"""One chunk of the Chapter 2 motor field-map dataset: the listed designs, in one FEMM process.

Usage, from a code folder holding data_gen/ (the Chapter 3 code of the 2026-10-31 dataset run)
and a copy of C2/femm_solver.py:
    python <B>/_runs/femm_port_fresh.py <port> make_fieldmaps <designs.npy> <currents.npy> <out> <i,j,...>

Design i is the IPM motor of Chapter 3, drawn by data_gen.geometry_ipm.build_ipm (unchanged), with
the rotor at its reference angle (theta_e = 0, d-axis on phase A). It is solved at the currents of
row i of currents.npy, shape (n_designs, n_points, 2), (i_d, i_q) in peak amperes, and after each
solve femm_solver's mesh reader reads the whole solution, as for the coil maps of Section 2.3.
FEMM's block groups only say stator (1), rotor (2) or air (0), so a triangle's material is taken
from where its centroid lies: in a slot copper, in a magnet magnet, other stator or rotor triangles
iron. The labels 0 air, 1 iron, 2 copper, 3 magnet are those grid_cache.py stores.
Row i goes to <out>/design_<i+1:03d>/maps.pkl, a list of samples shaped like the coil dataset's;
a design that has maps.pkl is skipped, so a stopped run resumes.
"""
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import femm
import numpy as np

from data_gen.config import Config, IPMGeometry
from data_gen.design_space import geometry_from_params, is_feasible, param_names
from data_gen.dq_excitation import inverse_park, validate_sum_zero
from data_gen.geometry_ipm import build_ipm
from femm_solver import FEMMSolver

AIR, IRON, COPPER, MAGNET = 0, 1, 2, 3
MATERIAL_MAP = {"Air": AIR, "M-19 Steel": IRON, "Copper": COPPER, "NdFeB_42": MAGNET}
log = logging.getLogger("make_fieldmaps")


def materials(centroids, groups, g):
    """Material label of each triangle from its FEMM group and where its centroid lies."""
    x, y = centroids[:, 0], centroids[:, 1]
    r = np.hypot(x, y)
    mat = np.where(groups == 0, AIR, IRON).astype(np.uint8)
    pitch = 360.0 / g.num_slots                                   # slot k is centred on k * pitch
    off = (np.degrees(np.arctan2(y, x)) + pitch / 2) % pitch - pitch / 2
    slot = (groups == 1) & (r > g.R_stator_bore) & (r < g.R_stator_bore + g.slot_depth) \
        & (np.abs(off) < g.slot_angle_deg / 2)
    mat[slot] = COPPER
    r_mag = (g.R_rotor_outer + g.R_rotor_inner) / 2
    for p in range(g.num_poles):                                  # as geometry_ipm._draw_magnets
        th = np.radians(p * 360.0 / g.num_poles + g.rotor_offset_deg)
        dx, dy = x - r_mag * np.cos(th), y - r_mag * np.sin(th)
        along, across = dx * np.cos(th) + dy * np.sin(th), -dx * np.sin(th) + dy * np.cos(th)
        mag = (groups == 2) & (np.abs(along) < g.magnet_length / 2) & (np.abs(across) < g.magnet_width / 2)
        mat[mag] = MAGNET
    return mat


def solve_design(i, params, currents, out, reader):
    geom = geometry_from_params(params, IPMGeometry())
    ok, why = is_feasible(geom)
    if not ok:
        raise ValueError(f"design {i + 1} infeasible: {why}")
    cfg = Config(geom=geom, motor_type="ipm")
    out.mkdir(parents=True, exist_ok=True)
    build_ipm(cfg, str(out / "motor.fem"))                       # leaves the model open in FEMM
    samples = []
    for k, (i_d, i_q) in enumerate(currents):
        i_a, i_b, i_c = inverse_park(float(i_d), float(i_q), 0.0)
        validate_sum_zero(i_a, i_b, i_c)
        for name, amps in (("phase_A", i_a), ("phase_B", i_b), ("phase_C", i_c)):
            femm.mi_modifycircprop(name, 1, amps)
        t = time.time()
        femm.mi_analyze(1)
        femm.mi_loadsolution()
        solve_s = time.time() - t
        mesh = reader._extract_mesh(MATERIAL_MAP)
        mesh.element_materials = materials(mesh.element_centroids, mesh.element_materials, geom)
        mesh.analysis_time = time.time() - t
        femm.mo_close()
        peak = max(abs(i_a), abs(i_b), abs(i_c))
        samples.append({
            "design_id": i + 1, "point": k,
            "parameters": dict(zip(param_names(), map(float, params))),
            "excitation": {"i_d_A": float(i_d), "i_q_A": float(i_q), "theta_e_deg": 0.0,
                           "i_a_A": i_a, "i_b_A": i_b, "i_c_A": i_c,
                           "turns_per_slot": geom.turns_per_slot,
                           "ampere_turns": geom.turns_per_slot * peak},
            "solve_s": solve_s, "mesh_data": mesh})
        log.info("design %d point %d: i_d %+.1f A, i_q %+.1f A, %d nodes, solve %.2f s, read %.2f s",
                 i + 1, k, i_d, i_q, mesh.num_nodes, solve_s, mesh.analysis_time - solve_s)
    femm.mi_close()
    return samples


def main():
    designs, currents = np.load(sys.argv[1]), np.load(sys.argv[2])
    root, ids = Path(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    reader = FEMMSolver()
    for i in ids:
        out = root / f"design_{i + 1:03d}"
        if (out / "maps.pkl").exists():
            print(f"RESULT design_{i + 1:03d} done before, skipped", flush=True)
            continue
        t = time.time()
        try:
            samples = solve_design(i, designs[i], currents[i], out, reader)
            tmp = out / "maps.pkl.tmp"
            with open(tmp, "wb") as f:
                pickle.dump(samples, f, protocol=4)
            os.replace(tmp, out / "maps.pkl")                    # written last: marks the design done
            status = "ok"
        except Exception:
            log.exception("design_%03d failed", i + 1)
            status = "FAILED"
        print(f"RESULT design_{i + 1:03d} {status} {time.time() - t:.0f} s", flush=True)
    try:
        femm.closefemm()
    except Exception:
        log.exception("closefemm failed")


if __name__ == "__main__":
    main()
