"""Rotor-position stepping for the FEMM stages (Phases 1 and 3).

One magnetostatic solve gives the torque and flux linkages at one rotor angle,
and both ripple as the rotor turns. In the 12-slot/4-pole IPM the torque swings
by tens of N m over a 60 deg-elec period (6th harmonic), so a single position can
be far from the average, even of the wrong sign. The stages therefore solve every
(i_d, i_q) point at n rotor positions spread evenly over that period, turning the
currents with the rotor (theta_e = p * alpha), and average the results. n evenly
spaced positions cancel every ripple harmonic except multiples of 6n; n = 6 keeps
the average torque within about 2 % of a 12-position average.

The rotor is turned by rebuilding the model with rotor_offset_deg + alpha: the
drawing code places every rotor part (magnets, pockets, iron label) from that
one angle, while the stator and the air gap stay where they are.
"""

from __future__ import annotations
from dataclasses import replace
from typing import Callable, List, Tuple

from .config import Config


def rotor_positions(cfg: Config) -> List[Tuple[float, float]]:
    """(alpha_mech_deg, theta_e_deg) for each rotor position, starting at theta_elec_deg."""
    n = max(1, int(cfg.sweep.n_rotor_positions))
    step = cfg.sweep.rotor_span_elec_deg / n
    p = cfg.geom.num_pole_pairs
    out = []
    for k in range(n):
        theta_e = cfg.sweep.theta_elec_deg + k * step
        out.append((theta_e / p, theta_e))
    return out


def build_at(cfg: Config, builder: Callable[[Config, str], None], fem_path: str,
             alpha_mech_deg: float) -> None:
    """Build and save the model with the rotor turned by alpha (mechanical degrees)."""
    geom = replace(cfg.geom, rotor_offset_deg=cfg.geom.rotor_offset_deg + alpha_mech_deg)
    builder(replace(cfg, geom=geom), fem_path)


def close_documents() -> None:
    """Close the open solution and model, so FEMM does not pile up documents."""
    import femm  # noqa: WPS433
    for close in (femm.mo_close, femm.mi_close):
        try:
            close()
        except Exception:  # nothing open, or not supported by this FEMM client
            pass
