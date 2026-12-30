"""Loss models used in Stage 3.

Copper loss: analytical from i_d, i_q and per-phase resistance.

Iron (core) loss: lumped Steinmetz model, applied separately to the stator
yoke and the stator teeth:

    P_Fe = sum over {yoke, teeth} of (k_h f B_pk^a + k_e f^2 B_pk^2) * m_region

f = p * N_rpm / 60 is the electrical frequency and B_pk the peak flux density
of the region: the largest |B| among sample points spread around the yoke
(24) and at the tooth centres (12), over all solved rotor positions. Because
the samples sit at different electrical angles, together they trace the
region's flux-density waveform, so their maximum approximates its peak. The
model ignores minor loops, harmonics and rotor losses; a full calculation would
integrate the loss density over every iron element through one period.

Constants for typical M-19 silicon steel (literature values, room temperature):
    k_h ~ 0.02   [W/(kg * Hz * T^a)]
    k_e ~ 0.0001 [W/(kg * Hz^2 * T^2)]
    a   ~ 1.8 .. 2.0
Densities convert per-kg to per-m^3 via rho ~ 7650 kg/m^3.

For our small 12-slot/4-pole machine (stack 30 mm), rated iron loss should sit
in the few-watts to tens-of-watts range at thousands of rpm.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class IronLossParams:
    k_h_W_per_kg_Hz_Ta: float = 0.02
    k_e_W_per_kg_Hz2_T2: float = 0.0001
    steinmetz_a: float = 1.8
    rho_steel_kg_per_m3: float = 7650.0


# Copper winding resistance inputs.
COPPER_RESISTIVITY_OHM_M = 1.72e-8   # at 20 degC
SLOT_FILL_FACTOR = 0.4               # copper area / slot area, round enamelled wire


def coil_pitch_slots(winding) -> int:
    """Slots spanned by one coil: from slot 0 to the nearest slot of the same
    phase with the opposite polarity (3 for the full-pitch 12/4 winding, 1 for
    the 12/10 tooth coils). A pattern that gives its coil_pitch is taken at its word."""
    if hasattr(winding, "coil_pitch"):
        return winding.coil_pitch
    for k in range(1, len(winding.phases)):
        if winding.phases[k] == winding.phases[0] and winding.polarities[k] == -winding.polarities[0]:
            return k
    raise ValueError("winding pattern has no return slot for phase A")


def phase_resistance_ohm(geom, winding,
                         fill: float = SLOT_FILL_FACTOR,
                         rho_ohm_m: float = COPPER_RESISTIVITY_OHM_M) -> float:
    """Per-phase DC resistance of the winding drawn in FEMM.

    Each slot holds turns_per_slot conductors that share fill * slot area; a
    phase has num_slots/3 coil sides, i.e. half as many turns in series as
    conductors. A turn runs the stack length twice plus two end turns, each a
    semicircle over the coil pitch measured at mid-slot radius.
    """
    R_b = geom.R_stator_bore * 1e-3
    d = geom.slot_depth * 1e-3
    if hasattr(geom, "slot_area_mm2"):       # parallel-sided teeth (24-slot IPM)
        slot_area = geom.slot_area_mm2 * 1e-6
    else:                                    # slots of constant angular width
        slot_area = np.radians(geom.slot_angle_deg) / 2.0 * ((R_b + d) ** 2 - R_b ** 2)
    conductor_area = fill * slot_area / geom.turns_per_slot
    turns_in_series = geom.num_slots // 3 * geom.turns_per_slot / 2.0
    r_mid = R_b + d / 2.0
    pitch = coil_pitch_slots(winding) * 2.0 * np.pi * r_mid / geom.num_slots
    turn_length = 2.0 * geom.stack_length_mm * 1e-3 + 2.0 * (np.pi / 2.0) * pitch
    return float(rho_ohm_m * turns_in_series * turn_length / conductor_area)


def copper_loss_W(i_d: float, i_q: float, R_s_ohm: float) -> float:
    """3-phase copper loss for amplitude-invariant d-q currents (PEAK values).

    P_Cu_3ph = 3 * R_s * I_rms_per_phase^2
    With I_rms = I_peak / sqrt(2) and I_peak = sqrt(i_d^2 + i_q^2):
    P_Cu_3ph = (3/2) * R_s * (i_d^2 + i_q^2)
    """
    return 1.5 * R_s_ohm * (i_d * i_d + i_q * i_q)


def iron_loss_W(
    B_peak_T: float,
    f_elec_Hz: float,
    V_iron_m3: float,
    params: IronLossParams = IronLossParams(),
) -> float:
    """Lumped Steinmetz iron loss given a representative B_peak (T)."""
    if f_elec_Hz <= 0 or V_iron_m3 <= 0 or B_peak_T <= 0:
        return 0.0
    mass_kg = params.rho_steel_kg_per_m3 * V_iron_m3
    hyst = params.k_h_W_per_kg_Hz_Ta * f_elec_Hz * (B_peak_T ** params.steinmetz_a)
    eddy = params.k_e_W_per_kg_Hz2_T2 * (f_elec_Hz * B_peak_T) ** 2
    return float((hyst + eddy) * mass_kg)


def electrical_frequency_Hz(N_rpm: float, pole_pairs: int) -> float:
    return pole_pairs * N_rpm / 60.0


def efficiency(T_em_Nm: float, omega_m_rad_s: float, P_Cu_W: float, P_Fe_W: float) -> float:
    """Motoring efficiency = P_mech / (P_mech + P_Cu + P_Fe).

    Returns 0.0 if the operating point produces no shaft power.
    """
    P_mech = T_em_Nm * omega_m_rad_s
    if P_mech <= 0:
        return 0.0
    P_total = P_mech + P_Cu_W + P_Fe_W
    return float(P_mech / P_total)


def omega_mech_rad_s(N_rpm: float) -> float:
    return 2.0 * np.pi * N_rpm / 60.0


def stator_iron_volumes_m3(geom) -> tuple[float, float]:
    """(yoke, teeth) volumes of the stator iron.

    The yoke (back iron) is the annulus from R_slot_bottom to R_stator_outer.
    The teeth fill the annulus from R_stator_bore to R_slot_bottom except the
    slots, which are sectors of slot_angle_deg each.
    """
    R_so = geom.R_stator_outer * 1e-3
    R_sb = geom.R_stator_bore * 1e-3
    R_slot_bot = (geom.R_stator_bore + geom.slot_depth) * 1e-3
    L = geom.stack_length_mm * 1e-3
    V_yoke = np.pi * (R_so ** 2 - R_slot_bot ** 2) * L
    if hasattr(geom, "teeth_area_mm2"):      # parallel-sided teeth (24-slot IPM)
        return float(V_yoke), float(geom.teeth_area_mm2 * 1e-6 * L)
    slot_angular_fraction = (geom.num_slots * np.radians(geom.slot_angle_deg)) / (2 * np.pi)
    V_teeth = np.pi * (R_slot_bot ** 2 - R_sb ** 2) * (1.0 - slot_angular_fraction) * L
    return float(V_yoke), float(V_teeth)


def stator_iron_volume_m3(geom) -> float:
    """Approximate stator back-iron + tooth volume (excluding slots).

    Stator back-iron is an annulus from R_slot_bottom to R_stator_outer.
    Teeth are approximated as filling (1 - slot_fill) of the annulus from
    R_stator_bore to R_slot_bottom.
    """
    R_so = geom.R_stator_outer * 1e-3
    R_sb = geom.R_stator_bore * 1e-3
    R_slot_bot = (geom.R_stator_bore + geom.slot_depth) * 1e-3
    L = geom.stack_length_mm * 1e-3
    # Back-iron annulus
    A_back = np.pi * (R_so ** 2 - R_slot_bot ** 2)
    # Tooth region: annulus minus slot volume (approximating slots as wedges)
    slot_angular_fraction = (geom.num_slots * np.radians(geom.slot_angle_deg)) / (2 * np.pi)
    A_tooth_annulus = np.pi * (R_slot_bot ** 2 - R_sb ** 2) * (1.0 - slot_angular_fraction)
    return (A_back + A_tooth_annulus) * L
