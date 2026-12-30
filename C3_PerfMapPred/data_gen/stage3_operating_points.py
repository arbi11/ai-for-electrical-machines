"""Stage 3: re-run FEMM at each (N*, T*) operating point and compute losses.

Workflow:
    1. Use the polynomial fits + TrajectorySolver to find an initial (i_d, i_q)
       guess that satisfies V/I limits and produces T close to the target.
    2. Run FEMM at that (i_d, i_q) at every rotor position (rotor_positions.py)
       to get the rotor-averaged T_em, lambda_d, lambda_q, and the peak flux
       density in the stator yoke and teeth (for iron loss).
    3. Compute Cu loss (analytical), Fe loss (lumped Steinmetz), efficiency.

This stage IS slow (one FEMM solve per operating point), but it gives the
ground-truth data for the efficiency map. Skipping Phase-3 and trying to
estimate eta purely from polynomial fits would inherit the ~13 % torque-fit
error and the lossless d-q model assumption.
"""

from __future__ import annotations
import logging
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

from .config import Config, OperatingGrid
from .control_strategies import TrajectorySolver
from .dq_excitation import inverse_park, park_flux
from .losses import (
    IronLossParams,
    copper_loss_W,
    iron_loss_W,
    electrical_frequency_Hz,
    omega_mech_rad_s,
    efficiency,
    stator_iron_volumes_m3,
)
from .rotor_positions import build_at, close_documents, rotor_positions


log = logging.getLogger(__name__)


@dataclass
class Phase3Row:
    N_rpm: float
    T_target_Nm: float
    T_em_Nm: float          # FEMM, averaged over the rotor positions
    i_d_A: float
    i_q_A: float
    lambda_d_Wb: float
    lambda_q_Wb: float
    B_peak_iron_T: float    # stator yoke
    B_peak_tooth_T: float   # stator teeth
    P_cu_W: float
    P_fe_W: float
    P_mech_W: float
    eta: float
    regime: str             # MTPA / FW / MTPV / interior
    T_em_min_Nm: float      # torque ripple over the rotor positions
    T_em_max_Nm: float
    R_s_ohm: float
    n_positions: int


def _b_peak(femm, points) -> float:
    """Largest |B| over the given (radius_mm, angle_deg) sample points."""
    b_peak = 0.0
    for r, ang_deg in points:
        bx, by = femm.mo_getb(r * np.cos(np.radians(ang_deg)), r * np.sin(np.radians(ang_deg)))
        b_peak = max(b_peak, float(np.hypot(bx, by)))
    return b_peak


def _stator_sample_points(geom):
    """Sample points for the iron-loss flux densities: 24 around the middle of
    the yoke, and the 12 tooth centres at mid-slot depth."""
    r_yoke = (geom.R_stator_outer + (geom.R_stator_bore + geom.slot_depth)) / 2.0
    r_tooth = geom.R_stator_bore + geom.slot_depth / 2.0
    pitch = 360.0 / geom.num_slots
    yoke = [(r_yoke, a) for a in np.linspace(0.0, 360.0, 24, endpoint=False)]
    teeth = [(r_tooth, pitch / 2.0 + k * pitch) for k in range(geom.num_slots)]
    return yoke, teeth


def _stator_iron_b_peak(femm, geom) -> float:
    """Peak |B| among the 24 yoke sample points (kept for older callers)."""
    return _b_peak(femm, _stator_sample_points(geom)[0])


def _solve_femm_at(femm, cfg: Config, i_d: float, i_q: float, theta_e: Optional[float] = None):
    """Set i_d, i_q in FEMM at electrical angle theta_e (default: the configured
    one), solve, and return (T_em, lambda_d, lambda_q, B_peak_yoke_T, B_peak_tooth_T)."""
    if theta_e is None:
        theta_e = cfg.sweep.theta_elec_deg
    i_a, i_b, i_c = inverse_park(i_d, i_q, theta_e)
    femm.mi_modifycircprop("phase_A", 1, i_a)
    femm.mi_modifycircprop("phase_B", 1, i_b)
    femm.mi_modifycircprop("phase_C", 1, i_c)
    femm.mi_analyze(1)
    femm.mi_loadsolution()

    lam_a = femm.mo_getcircuitproperties("phase_A")[2]
    lam_b = femm.mo_getcircuitproperties("phase_B")[2]
    lam_c = femm.mo_getcircuitproperties("phase_C")[2]
    lam_d, lam_q = park_flux(lam_a, lam_b, lam_c, theta_e)

    femm.mo_groupselectblock(2)
    torque = femm.mo_blockintegral(22)
    femm.mo_clearblock()

    yoke, teeth = _stator_sample_points(cfg.geom)
    return float(torque), float(lam_d), float(lam_q), _b_peak(femm, yoke), _b_peak(femm, teeth)


def build_target_grid(envelope_df: pd.DataFrame, n_speeds: int, n_torques: int,
                      grid: Optional[OperatingGrid] = None) -> list[tuple[float, float]]:
    """Pick (N*, T*) targets evenly spaced under the operating envelope.

    For each of n_speeds speeds across [0, max_speed], use the Phase-2
    envelope to look up T_max(N), then distribute n_torques levels from
    a small positive value up to T_max(N). `grid` can place the speeds at given
    fractions of the range and set the smallest envelope torque kept.
    """
    grid = grid or OperatingGrid()
    if envelope_df.empty:
        return []
    feas = envelope_df[envelope_df["regime"] != "infeasible"].copy()
    if feas.empty:
        return []
    N_lo, N_hi = feas["N_rpm"].min() + 100.0, feas["N_rpm"].max() - 100.0
    if grid.speed_fractions is None:
        N_grid = np.linspace(N_lo, N_hi, n_speeds)
    else:
        N_grid = N_lo + np.asarray(grid.speed_fractions) * (N_hi - N_lo)
    T_floor = 0.5 if grid.min_envelope_frac is None else grid.min_envelope_frac * float(feas["T_em_Nm"].max())
    targets: list[tuple[float, float]] = []
    for N in N_grid:
        T_env = float(np.interp(N, feas["N_rpm"].values, feas["T_em_Nm"].values))
        # Skip vanishingly small envelopes
        if T_env <= T_floor:
            continue
        T_levels = np.linspace(T_env * 0.05, T_env * 0.98, n_torques)
        for T in T_levels:
            targets.append((float(N), float(T)))
    return targets


def run_phase3_sweep(
    cfg: Config,
    solver: TrajectorySolver,
    envelope_df: pd.DataFrame,
    n_speeds: int = 8,
    n_torques: int = 6,
    iron_params: IronLossParams = IronLossParams(),
    builder: Optional[Callable[[Config, str], None]] = None,
    fem_path: Optional[str] = None,
) -> pd.DataFrame:
    """Sweep the (N*, T*) targets and run FEMM at each.

    With `builder` and `fem_path`, the model is rebuilt at each rotor position
    (rotor_positions.py) and every operating point is solved there; torque and
    flux linkages are averaged over the positions and the flux-density peaks
    are taken over all of them. Without `builder`, the caller must have built
    the model already, and it is solved at theta_elec_deg only.
    """
    import femm  # noqa: WPS433

    targets = build_target_grid(envelope_df, n_speeds, cfg.grid.n_torques or n_torques, cfg.grid)
    T_tol = 0.3
    if cfg.grid.torque_tolerance_frac is not None:
        T_tol = cfg.grid.torque_tolerance_frac * float(envelope_df["T_em_Nm"].max())
    log.info("Phase 3 sweep: %d (N, T) target points", len(targets))

    V_yoke, V_teeth = stator_iron_volumes_m3(cfg.geom)
    log.info("Stator iron volume (approx): yoke %.3e m^3, teeth %.3e m^3", V_yoke, V_teeth)
    log.info("Phase resistance: %.4f ohm", cfg.limits.R_s_ohm)

    ops = []
    for k, (N_rpm, T_target) in enumerate(targets, start=1):
        op = solver.solve_for_target_torque(N_rpm, T_target, T_tolerance_Nm=T_tol)
        if op is None:
            log.info("[%3d/%d] N=%.0f rpm, T*=%.2f Nm -> infeasible, skipping",
                     k, len(targets), N_rpm, T_target)
            continue
        ops.append((N_rpm, T_target, op))

    if builder is not None:
        positions = rotor_positions(cfg)
    else:
        positions = [(0.0, cfg.sweep.theta_elec_deg)]
    results = [[] for _ in ops]
    for j, (alpha, theta_e) in enumerate(positions, start=1):
        if builder is not None:
            build_at(cfg, builder, fem_path, alpha)
        t0 = time.time()
        for res, (N_rpm, T_target, op) in zip(results, ops):
            res.append(_solve_femm_at(femm, cfg, op.i_d_A, op.i_q_A, theta_e))
        log.info("Rotor position %d/%d (theta_e=%.1f deg): %d operating points in %.1f s",
                 j, len(positions), theta_e, len(ops), time.time() - t0)
        if builder is not None:
            close_documents()

    rows: list[Phase3Row] = []
    for k, (res, (N_rpm, T_target, op)) in enumerate(zip(results, ops), start=1):
        arr = np.array(res)                  # columns: T, lam_d, lam_q, B_yoke, B_tooth
        T_em, lam_d, lam_q = arr[:, 0].mean(), arr[:, 1].mean(), arr[:, 2].mean()
        B_yoke, B_tooth = arr[:, 3].max(), arr[:, 4].max()

        P_cu = copper_loss_W(op.i_d_A, op.i_q_A, cfg.limits.R_s_ohm)
        f_e = electrical_frequency_Hz(N_rpm, cfg.geom.num_pole_pairs)
        P_fe = (iron_loss_W(B_yoke, f_e, V_yoke, iron_params)
                + iron_loss_W(B_tooth, f_e, V_teeth, iron_params))
        omega_m = omega_mech_rad_s(N_rpm)
        P_mech = T_em * omega_m
        eta = efficiency(T_em, omega_m, P_cu, P_fe)

        rows.append(Phase3Row(
            N_rpm=N_rpm,
            T_target_Nm=T_target,
            T_em_Nm=float(T_em),
            i_d_A=op.i_d_A,
            i_q_A=op.i_q_A,
            lambda_d_Wb=float(lam_d),
            lambda_q_Wb=float(lam_q),
            B_peak_iron_T=float(B_yoke),
            B_peak_tooth_T=float(B_tooth),
            P_cu_W=P_cu,
            P_fe_W=P_fe,
            P_mech_W=P_mech,
            eta=eta,
            regime=op.regime,
            T_em_min_Nm=float(arr[:, 0].min()),
            T_em_max_Nm=float(arr[:, 0].max()),
            R_s_ohm=float(cfg.limits.R_s_ohm),
            n_positions=len(positions),
        ))

        log.info(
            "[%3d/%d] N=%6.0f rpm  T*=%5.2f  T_em=%5.2f Nm  i=(%+5.1f, %+5.1f) A  "
            "B_pk yoke/tooth=%.3f/%.3f T  P_cu=%.1fW P_fe=%.1fW  eta=%5.3f  (%s)",
            k, len(ops), N_rpm, T_target, T_em,
            op.i_d_A, op.i_q_A, B_yoke, B_tooth, P_cu, P_fe, eta, op.regime,
        )

    df = pd.DataFrame([r.__dict__ for r in rows])
    if not df.empty:
        log.info("Phase 3 complete. eta range: [%.3f, %.3f]  (%d rows)",
                 df["eta"].min(), df["eta"].max(), len(df))
    return df
