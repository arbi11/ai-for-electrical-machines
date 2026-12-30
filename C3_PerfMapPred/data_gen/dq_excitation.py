"""Park / inverse-Park transforms (amplitude-invariant, right-handed d-q frame).

The d-axis points along a rotor north pole; the q-axis leads it by 90 electrical
degrees in the direction of rotation (counter-clockwise, the direction in which
FEMM counts positive torque). In this frame the motoring torque is

    T_em = (3/2) * p * (lambda_d * i_q - lambda_q * i_d)

and the voltage equations used in Phase 2 are u_d = R i_d - omega_e lambda_q,
u_q = R i_q + omega_e lambda_d.

The amplitude-invariant inverse Park gives:
    peak phase current magnitude = sqrt(i_d^2 + i_q^2)

i_a, i_b, i_c always sum to zero (no neutral current).
"""

from __future__ import annotations
import numpy as np
from typing import Tuple


def inverse_park(i_d: float, i_q: float, theta_elec_deg: float = 0.0) -> Tuple[float, float, float]:
    """d-q peak currents -> a, b, c phase currents (peak).

    theta_elec_deg is the electrical angle of the d-axis from the phase-A axis.
    """
    theta = np.radians(theta_elec_deg)
    i_a = i_d * np.cos(theta) - i_q * np.sin(theta)
    i_b = i_d * np.cos(theta - 2 * np.pi / 3) - i_q * np.sin(theta - 2 * np.pi / 3)
    i_c = i_d * np.cos(theta + 2 * np.pi / 3) - i_q * np.sin(theta + 2 * np.pi / 3)
    return float(i_a), float(i_b), float(i_c)


def park_flux(lambda_a: float, lambda_b: float, lambda_c: float,
              theta_elec_deg: float = 0.0) -> Tuple[float, float]:
    """3-phase flux linkages -> (lambda_d, lambda_q) in the d-q frame.

        lambda_d =  (2/3) [lambda_a cos(t) + lambda_b cos(t - 120) + lambda_c cos(t + 120)]
        lambda_q = -(2/3) [lambda_a sin(t) + lambda_b sin(t - 120) + lambda_c sin(t + 120)]

    All three phases are used, so a zero-sequence flux (the part common to the
    three phases, mostly the magnet's 3rd harmonic) drops out, as it does for a
    star-connected winding. The phase fluxes need not sum to zero.
    """
    theta = np.radians(theta_elec_deg)
    angles = (theta, theta - 2 * np.pi / 3, theta + 2 * np.pi / 3)
    lams = (lambda_a, lambda_b, lambda_c)
    lambda_d = 2.0 / 3.0 * sum(l * np.cos(a) for l, a in zip(lams, angles))
    lambda_q = -2.0 / 3.0 * sum(l * np.sin(a) for l, a in zip(lams, angles))
    return float(lambda_d), float(lambda_q)


def validate_sum_zero(i_a: float, i_b: float, i_c: float, tol: float = 1e-6) -> None:
    s = abs(i_a + i_b + i_c)
    if s > tol:
        raise ValueError(f"Phase currents do not sum to zero: {s:.3e}")
