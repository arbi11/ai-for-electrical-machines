"""Stage-1 characterization: sparse 9-point (i_d, i_q) FEA sweep.

For each rotor position (see rotor_positions.py) and each (i_d, i_q) on the
configured sparse grid:
    1. Inverse Park -> 3-phase peak currents (i_a, i_b, i_c) at theta_e.
    2. Write currents into FEMM circuits.
    3. Solve magnetostatic.
    4. Read phase flux linkages lambda_a, lambda_b, lambda_c from
       mo_getcircuitproperties.
    5. Park transform -> (lambda_d, lambda_q).
    6. Electromagnetic torque via mo_blockintegral(22) on the rotor group.
The torque and d-q flux linkages of each point are then averaged over the
rotor positions.

Returns a pandas.DataFrame with one row per sample point.
"""

from __future__ import annotations
import logging
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from .config import Config, i_d_q_grid
from .dq_excitation import inverse_park, park_flux, validate_sum_zero
from .rotor_positions import build_at, close_documents, rotor_positions


log = logging.getLogger(__name__)


@dataclass
class SamplePoint:
    """One (i_d, i_q) point at one rotor position (theta_e)."""
    i_d_A: float
    i_q_A: float
    theta_e_deg: float
    i_a_A: float
    i_b_A: float
    i_c_A: float
    lambda_a_Wb: float
    lambda_b_Wb: float
    lambda_c_Wb: float
    lambda_d_Wb: float
    lambda_q_Wb: float
    torque_Nm: float
    solve_s: float


def _set_phase_currents(femm, i_a: float, i_b: float, i_c: float) -> None:
    femm.mi_modifycircprop("phase_A", 1, i_a)
    femm.mi_modifycircprop("phase_B", 1, i_b)
    femm.mi_modifycircprop("phase_C", 1, i_c)


def _solve_and_extract(femm, cfg: Config) -> tuple[float, float, float, float]:
    """Solve, then return (lambda_a, lambda_b, lambda_c, torque_Nm)."""
    femm.mi_analyze(1)        # 1 = hidden window
    femm.mi_loadsolution()

    # Phase flux linkages (index 2 of mo_getcircuitproperties output).
    lam_a = femm.mo_getcircuitproperties("phase_A")[2]
    lam_b = femm.mo_getcircuitproperties("phase_B")[2]
    lam_c = femm.mo_getcircuitproperties("phase_C")[2]

    # Torque on rotor group (group 2).
    femm.mo_groupselectblock(2)
    torque = femm.mo_blockintegral(22)
    femm.mo_clearblock()
    return float(lam_a), float(lam_b), float(lam_c), float(torque)


def run_sparse_sweep(
    cfg: Config,
    builder: Optional[Callable[[Config, str], None]] = None,
    fem_path: Optional[str] = None,
    per_position_csv: Optional[str] = None,
) -> pd.DataFrame:
    """Run the sparse (i_d, i_q) sweep and return a tidy DataFrame.

    With `builder` (build_ipm or build_fscw) and `fem_path`, the model is rebuilt
    at each of cfg.sweep.n_rotor_positions rotor positions and every point is
    solved there; lambda_d, lambda_q and torque_Nm are the averages over the
    positions, with the spread in torque_min_Nm / torque_max_Nm. The phase
    quantities (i_a ... lambda_c) are those of the first position. Every
    individual solve is written to `per_position_csv` if given.

    Without `builder`, the model must already be built and open (see
    geometry_ipm.build_ipm) and is solved at theta_elec_deg only.
    """
    import femm  # noqa: WPS433

    grid = i_d_q_grid(cfg.sweep)
    if builder is not None:
        positions = rotor_positions(cfg)
    else:
        positions = [(0.0, cfg.sweep.theta_elec_deg)]
    log.info("Starting sparse sweep: %d points x %d rotor positions (theta_e = %s deg)",
             len(grid), len(positions), ", ".join(f"{th:g}" for _, th in positions))

    samples: List[SamplePoint] = []
    for j, (alpha, theta_e) in enumerate(positions, start=1):
        t0 = time.time()
        if builder is not None:
            build_at(cfg, builder, fem_path, alpha)
        else:
            # Mesh once; we change currents only between solves, geometry is static.
            femm.mi_createmesh()
        log.info("Rotor position %d/%d: alpha=%.2f deg mech, theta_e=%.1f deg (model ready in %.2f s)",
                 j, len(positions), alpha, theta_e, time.time() - t0)

        for k, (i_d, i_q) in enumerate(grid, start=1):
            i_a, i_b, i_c = inverse_park(i_d, i_q, theta_e)
            validate_sum_zero(i_a, i_b, i_c)
            _set_phase_currents(femm, i_a, i_b, i_c)

            t_solve = time.time()
            lam_a, lam_b, lam_c, torque = _solve_and_extract(femm, cfg)
            solve_s = time.time() - t_solve

            lam_d, lam_q = park_flux(lam_a, lam_b, lam_c, theta_e)
            samples.append(SamplePoint(
                i_d_A=i_d, i_q_A=i_q, theta_e_deg=theta_e,
                i_a_A=i_a, i_b_A=i_b, i_c_A=i_c,
                lambda_a_Wb=lam_a, lambda_b_Wb=lam_b, lambda_c_Wb=lam_c,
                lambda_d_Wb=lam_d, lambda_q_Wb=lam_q,
                torque_Nm=torque, solve_s=solve_s,
            ))
            log.info(
                "  [%2d/%d] i_d=%+6.1f i_q=%+6.1f  lam_d=%+8.4f Wb  lam_q=%+8.4f Wb  T=%+8.3f Nm  (%.2fs)",
                k, len(grid), i_d, i_q, lam_d, lam_q, torque, solve_s,
            )
        if builder is not None:
            close_documents()

    per_pos = pd.DataFrame([s.__dict__ for s in samples])
    if per_position_csv is not None:
        per_pos.to_csv(per_position_csv, index=False)

    g = per_pos.groupby(["i_d_A", "i_q_A"], sort=False)
    df = g.first().drop(columns=["theta_e_deg"]).reset_index()
    df["lambda_d_Wb"] = g["lambda_d_Wb"].mean().values
    df["lambda_q_Wb"] = g["lambda_q_Wb"].mean().values
    df["torque_Nm"] = g["torque_Nm"].mean().values
    df["torque_min_Nm"] = g["torque_Nm"].min().values
    df["torque_max_Nm"] = g["torque_Nm"].max().values
    df["solve_s"] = g["solve_s"].sum().values
    df["n_positions"] = len(positions)
    log.info(
        "Sweep complete (averaged over %d positions).  lam_d in [%+.4f, %+.4f] Wb   "
        "lam_q in [%+.4f, %+.4f] Wb   T in [%+.3f, %+.3f] Nm",
        len(positions), df.lambda_d_Wb.min(), df.lambda_d_Wb.max(),
        df.lambda_q_Wb.min(), df.lambda_q_Wb.max(),
        df.torque_Nm.min(), df.torque_Nm.max(),
    )
    return df
