"""Single source of truth for motor geometry, materials, and sweep grid.

Units: millimetres for geometry; SI for everything else.
Currents are PEAK amperes throughout the pipeline; conversions to RMS happen
only at plot time (RMS = peak / sqrt(2)).
"""

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple, Union
import numpy as np


@dataclass
class IPMGeometry:
    # Stator
    R_stator_outer: float = 100.0      # mm
    R_stator_bore: float = 60.0        # mm
    num_slots: int = 12
    slot_depth: float = 25.0           # mm (radial)
    slot_angle_deg: float = 8.0        # tangential opening
    turns_per_slot: int = 50

    # Rotor.
    # num_poles=4 matches the 12-slot ABC-ABC distributed winding pattern in
    # WindingPattern below: each phase's 4 coils land at electrical angles
    # 0/180/0/180 deg with alternating polarity, so all four EMFs add
    # constructively. The previous 10-pole choice (from the original notebook)
    # gave zero net PM flux linkage in every phase -- a pole/winding mismatch,
    # not a geometry issue. Plan FSCW 12/10 (Option B) as a separate machine
    # once the 12/4 IPM is validated end-to-end.
    R_rotor_outer: float = 59.0        # mm  (=> 1.0 mm air gap)
    R_rotor_inner: float = 30.0        # mm
    num_poles: int = 4

    # Magnets: spoke type. Each magnet is a radial bar (magnet_length along the
    # radius, magnet_width across it), magnetised sideways through its width.
    # Neighbouring magnets are magnetised in opposite directions, so the two
    # magnets beside a pole piece both push flux into it (north) or pull flux
    # out of it (south), and each pole piece collects the flux of two magnet
    # faces. With R_rotor_outer=59 and R_magnet_center=44.5 a 26 mm magnet
    # leaves 1.5 mm iron bridges at both ends; they saturate and limit the
    # magnet flux that leaks around the ends.
    magnet_length: float = 26.0        # mm (radial)
    magnet_width: float = 8.0          # mm (tangential = magnetisation direction)
    # Optional air pockets along both long faces of each magnet (0 disables
    # them). With sideways magnetisation those faces are the magnet's pole
    # faces, so a pocket there sits in series with the magnet and only lowers
    # its flux; the spoke rotor uses none.
    flux_barrier_width: float = 0.0    # mm (tangential, each side)

    # Mechanical-degree offset of the magnet positions (magnets at offset +
    # k*90 deg). With 90 deg the pole piece between the magnets at 90 and 180
    # deg is a north pole centred on 135 deg, the axis of phase A (slots 0/3/6/9
    # with polarities +,-,+,-). An open-circuit solve at theta_elec_deg=0 then
    # gives lambda_d = +lambda_PM, lambda_q = 0.
    rotor_offset_deg: float = 90.0

    # Stack
    stack_length_mm: float = 30.0      # axial depth; FEMM uses this directly

    @property
    def num_pole_pairs(self) -> int:
        return self.num_poles // 2

    @property
    def air_gap_mm(self) -> float:
        return self.R_stator_bore - self.R_rotor_outer


@dataclass
class FSCWGeometry:
    """12-slot/10-pole fractional-slot concentrated-winding PM motor with
    surface-mount magnets.

    Rotor has no interior cavities/barriers - magnets sit on the rotor surface.
    Stator winding is concentrated (one coil per tooth) with the EMETOR-standard
    AA'CC'BB'AA'CC'BB' double-layer-equivalent pattern; winding factor ~0.933.
    """
    # Stator (same shape as IPM)
    R_stator_outer: float = 100.0      # mm
    R_stator_bore: float = 60.0        # mm
    num_slots: int = 12
    slot_depth: float = 25.0           # mm (radial)
    slot_angle_deg: float = 8.0        # tangential opening
    turns_per_slot: int = 50

    # Rotor
    R_rotor_outer: float = 59.0        # mm  (=> 1.0 mm air gap)
    R_rotor_inner: float = 30.0        # mm
    num_poles: int = 10

    # Surface magnets (rectangular approximation of arc magnets).
    # `magnet_thickness` is radial extent (sits on the rotor outer surface);
    # `magnet_width` is tangential extent.
    magnet_thickness: float = 4.0      # mm (radial)
    magnet_width: float = 14.0         # mm (tangential)

    # Pole alignment: rotor offset (magnet centres at offset + k*36 deg, the
    # first one a north pole) so that the open-circuit phase-A flux linkage is
    # maximal positive at electrical theta = 0, i.e. the d-axis points at a
    # north pole. Phase A's coils sit around the teeth at 15 deg (slots 0/1,
    # +/-) and 195 deg (slots 6/7, -/+); with 5 pole pairs its flux linkage
    # goes as -sin(5*phi_N + 15 deg), largest at phi_N = 51 deg (= -21 deg).
    rotor_offset_deg: float = 51.0

    # Stack
    stack_length_mm: float = 30.0      # axial depth

    @property
    def num_pole_pairs(self) -> int:
        return self.num_poles // 2

    @property
    def air_gap_mm(self) -> float:
        return self.R_stator_bore - self.R_rotor_outer

    # For interface parity with IPMGeometry. The FSCW build doesn't draw
    # flux barriers but downstream code checks the attribute.
    @property
    def flux_barrier_width(self) -> float:
        return 0.0

    # Surface magnets have no "magnet_length" in the IPM sense; expose the
    # radial dimension under both names so design-space code can compose
    # uniformly.
    @property
    def magnet_length(self) -> float:
        return self.magnet_thickness


@dataclass
class IPM24Geometry:
    """24-slot/4-pole interior-PM motor: one flat bar magnet per pole with an
    angled air pocket at each end, parallel-sided teeth with tooth tips.

    The twelve dimensions of the reference design are the defaults; each one is
    varied by +/-50 % in the design space (design_space.py). The stator outer
    radius is fixed. Lengths in mm.
    """
    # Stator
    back_iron: float = 18.0            # yoke thickness behind the slots
    tooth_width: float = 5.8           # parallel-sided teeth
    tooth_tip_depth: float = 3.0       # bore to the start of the slot body
    slot_opening: float = 1.0          # gap between two tooth tips
    air_gap: float = 1.0
    stack_length_mm: float = 100.0     # axial depth; FEMM uses this directly
    # Rotor
    R_rotor_outer: float = 50.0
    magnet_inset: float = 18.0         # rotor surface to the magnet's outer face, on the pole's axis
    magnet_thickness: float = 4.0
    magnet_half_width: float = 15.0    # the magnet is twice this wide
    barrier_angle_deg: float = 45.0    # air pocket against the magnet's long direction
    bridge: float = 1.5                # iron between an air pocket and the rotor surface

    # Fixed across designs
    R_stator_outer: float = 91.5
    num_slots: int = 24
    num_poles: int = 4
    turns_per_slot: int = 8
    shaft_ratio: float = 0.36          # shaft hole radius / rotor radius
    half_web: float = 1.8              # half the iron between the pockets of neighbouring poles

    # Angle of the first pole's centre. With slots centred on k*15 deg and the
    # winding of IPM24WindingPattern the axis of phase A is at 142.5 deg, so an
    # open-circuit solve at theta_elec_deg=0 gives lambda_d = +lambda_PM, lambda_q = 0.
    rotor_offset_deg: float = 142.5

    @property
    def num_pole_pairs(self) -> int:
        return self.num_poles // 2

    @property
    def air_gap_mm(self) -> float:
        return self.air_gap

    @property
    def R_stator_bore(self) -> float:
        return self.R_rotor_outer + self.air_gap

    @property
    def R_slot_top(self) -> float:
        return self.R_stator_bore + self.tooth_tip_depth

    @property
    def R_slot_bottom(self) -> float:
        return self.R_stator_outer - self.back_iron

    @property
    def slot_depth(self) -> float:
        """Bore to slot bottom, tooth tip included (as in the other two motors)."""
        return self.R_slot_bottom - self.R_stator_bore

    @property
    def R_rotor_inner(self) -> float:
        return self.shaft_ratio * self.R_rotor_outer

    @property
    def slot_area_mm2(self) -> float:
        """Copper region of one slot: its share of the annulus minus one tooth."""
        r1, r2 = self.R_slot_top, self.R_slot_bottom
        return np.pi * (r2 ** 2 - r1 ** 2) / self.num_slots - self.tooth_width * (r2 - r1)

    @property
    def teeth_area_mm2(self) -> float:
        """Iron of all teeth, with their tips."""
        r0, r1, r2 = self.R_stator_bore, self.R_slot_top, self.R_slot_bottom
        tips = np.pi * (r1 ** 2 - r0 ** 2) - self.num_slots * self.slot_opening * (r1 - r0)
        return self.num_slots * self.tooth_width * (r2 - r1) + tips


@dataclass
class FSCW12Geometry:
    """12-slot/10-pole motor with a concentrated double-layer winding (one coil on
    every tooth) and flat-bottomed surface magnets.

    The ten dimensions of the reference design are the defaults; each one is varied
    by +/-50 % in the design space (design_space.py). The stator outer radius is
    fixed. Lengths in mm.
    """
    # Stator
    back_iron: float = 13.0            # yoke thickness behind the slots
    tooth_width: float = 25.0          # parallel-sided teeth
    tooth_tip_depth: float = 4.3       # thickness of a tooth tip at the slot opening
    slot_opening: float = 7.0          # gap between two tooth tips
    air_gap: float = 1.0
    stack_length_mm: float = 115.0     # axial depth; FEMM uses this directly
    # Rotor
    R_rotor_outer: float = 122.5       # outer face of the magnets
    magnet_thickness: float = 12.5     # on the magnet's axis
    magnet_width: float = 60.0
    magnet_gap: float = 0.25           # smallest distance allowed between two magnets

    # Fixed across designs
    R_stator_outer: float = 182.5
    num_slots: int = 12
    num_poles: int = 10
    turns_per_coil: int = 5
    shoulder_angle_deg: float = 15.2   # underside of the tooth tips
    rotor_yoke_ratio: float = 0.15     # iron under the magnets / rotor radius

    # Angle of the first north pole's centre. With slots centred on k*30 deg and the
    # winding of FSCW12WindingPattern an open-circuit solve at theta_elec_deg=0
    # gives lambda_d = +lambda_PM, lambda_q = 0.
    rotor_offset_deg: float = 18.0

    @property
    def num_pole_pairs(self) -> int:
        return self.num_poles // 2

    @property
    def turns_per_slot(self) -> int:
        """Conductors in one slot: two coil sides."""
        return 2 * self.turns_per_coil

    @property
    def air_gap_mm(self) -> float:
        return self.air_gap

    @property
    def R_stator_bore(self) -> float:
        return self.R_rotor_outer + self.air_gap

    @property
    def R_slot_bottom(self) -> float:
        return self.R_stator_outer - self.back_iron

    @property
    def slot_depth(self) -> float:
        """Bore to slot bottom, tooth tip included (as in the other motors)."""
        return self.R_slot_bottom - self.R_stator_bore

    @property
    def R_rotor_inner(self) -> float:
        return (1.0 - self.rotor_yoke_ratio) * self.R_rotor_outer - self.magnet_thickness

    @property
    def slot_area_mm2(self) -> float:
        """Copper region of one slot (both layers)."""
        from .geometry_fscw12 import slot_local  # noqa: WPS433 (avoids an import cycle)
        return float(slot_local(self)["copper_area"])

    @property
    def teeth_area_mm2(self) -> float:
        """Iron of all teeth, with their tips."""
        ring = np.pi * (self.R_slot_bottom ** 2 - self.R_stator_bore ** 2)
        return ring - self.num_slots * (self.slot_area_mm2 + self.slot_opening * self.tooth_tip_depth)


@dataclass
class Materials:
    stator_steel: str = "M-19 Steel"   # FEMM library
    rotor_steel: str = "M-19 Steel"
    winding: str = "Copper"
    magnet_name: str = "NdFeB_42"
    magnet_mu_r: float = 1.05
    magnet_Hc_Am: float = 890_000.0    # A/m  (NdFeB-42 typical, per pyFEMM manual)


@dataclass
class WindingPattern:
    # 12-slot, 4-pole IPM distributed winding (A C B A C B ...) with alternating polarity.
    # Distributed because IPM's 4-pole field needs phases spread across ~3 slots per pole per phase.
    phases: Tuple[str, ...] = ("A", "C", "B", "A", "C", "B", "A", "C", "B", "A", "C", "B")
    polarities: Tuple[int, ...] = (+1, -1, +1, -1, +1, -1, +1, -1, +1, -1, +1, -1)


@dataclass
class FSCWWindingPattern:
    """12-slot/10-pole FSCW single-layer pattern: one coil on every other tooth,
    each slot holding one coil side. Winding factor 0.966.

    The six coils sit around the teeth at 15, 75, ..., 315 deg mech. With p=5
    pole pairs neighbouring coils are 300 deg ELECTRICAL apart, so their EMFs
    step by -60 deg, and a balanced three-phase set needs every other coil
    reversed: +A, -B, +C, -A, +B, -C around the stator. The two coils of a
    phase are 180 deg mech = 180 deg elec apart, hence wound in opposite
    directions so that they add at p=5 (slots 6-11 repeat slots 0-5 with the
    polarities flipped).

    The phase EMFs then sit 120 deg apart and phase B lags phase A for
    counter-clockwise rotation, as the right-handed d-q frame assumes. (The
    earlier pattern, coils +A, +C, +B, -A, -C, -B, put the phase EMFs 60 deg
    apart: balanced currents gave a forward field of 2/3 strength plus a
    backward field of 1/3.)
    """
    phases: Tuple[str, ...] = ("A", "A", "B", "B", "C", "C", "A", "A", "B", "B", "C", "C")
    polarities: Tuple[int, ...] = (+1, -1, -1, +1, +1, -1, -1, +1, +1, -1, -1, +1)


@dataclass
class IPM24WindingPattern:
    """24-slot, 4-pole distributed winding: two neighbouring slots per pole and
    phase (A A -C -C B B -A -A C C -B -B, repeated for the second pole pair),
    full pitch, all coils of a phase in series."""
    phases: Tuple[str, ...] = ("A", "A", "C", "C", "B", "B") * 4
    polarities: Tuple[int, ...] = (+1, +1, -1, -1, +1, +1, -1, -1, +1, +1, -1, -1) * 2


@dataclass
class FSCW12WindingPattern:
    """12-slot, 10-pole concentrated double-layer winding: a coil on every tooth, all
    coils of a phase in series; winding factor 0.933.

    Tooth k lies between slots k and k + 1. Neighbouring teeth are 150 deg electrical
    apart, which gives the sequence A B -B -C C A -A -B B C -C -A around the stator.
    A positive coil goes in slot k + 1 and returns in slot k, so its positive current
    drives flux from the tooth outwards into the yoke.
    """
    tooth_phases: Tuple[str, ...] = ("A", "B", "B", "C", "C", "A", "A", "B", "B", "C", "C", "A")
    tooth_polarities: Tuple[int, ...] = (+1, +1, -1, -1, +1, +1, -1, -1, +1, +1, -1, -1)
    coil_pitch: int = 1                # slots spanned by one coil


@dataclass
class SweepGrid:
    """Sparse 3x3 grid in (i_d, i_q) for Stage-1 characterization.

    The paper builds the lambda surfaces from 9 FEA samples + 2nd-degree poly,
    not from a dense brute-force grid.
    """
    i_d_peak_A: Tuple[float, ...] = (-100.0, -50.0, 0.0)   # IPM: i_d <= 0 typical
    i_q_peak_A: Tuple[float, ...] = (0.0, 50.0, 100.0)
    theta_elec_deg: float = 0.0                            # d-axis aligned with phase A
    # Each (i_d, i_q) point is solved at n_rotor_positions rotor positions spread
    # evenly over rotor_span_elec_deg (one torque-ripple period) and averaged; see
    # rotor_positions.py. A single position misreads the average torque.
    n_rotor_positions: int = 6
    rotor_span_elec_deg: float = 60.0


@dataclass
class FEMMSolver:
    problem_type: int = 0              # 0 = magnetostatic
    units: str = "millimeters"
    symmetry: str = "planar"
    precision: float = 1e-8
    min_angle_deg: float = 30
    air_gap_mesh_mm: float = 0.5       # finer mesh in the gap
    boundary_size_factor: float = 3.0  # air box = factor * stator OD
    # Hide the FEMM main window. True is preferred for headless / parallel
    # sweeps; flip to False if you want to inspect the geometry visually.
    hide_window: bool = True


@dataclass
class MachineLimits:
    """Drive-side limits used by the Phase 2 control-strategy solver.

    Currents are PEAK amperes (matching the sweep grid).
    V_max_peak_V is peak per-phase voltage; with sinusoidal PWM and a 350 V
    DC bus, V_DC * 1/sqrt(3) ~ 200 V is a typical envelope.
    """
    I_max_peak_A: float = 100.0
    V_max_peak_V: float = 200.0
    # Per-phase resistance. None = computed from the drawn winding (slot area,
    # fill factor, turns, end turns; see losses.phase_resistance_ohm) when the
    # Config is created, so it follows each design's geometry.
    R_s_ohm: Optional[float] = None
    max_speed_rpm: float = 8000.0
    # If set, the top speed is this multiple of the design's own base speed (where
    # the voltage limit first binds at full torque) instead of max_speed_rpm.
    max_speed_over_base: Optional[float] = None


@dataclass
class OperatingGrid:
    """Where Phase 3 places its (speed, torque) points. The defaults spread the
    speeds evenly; speed_fractions places them at fractions of the top speed."""
    speed_fractions: Optional[Tuple[float, ...]] = None
    n_torques: Optional[int] = None              # None = the caller's count
    # Torque tolerance when looking up a target's currents, and the smallest
    # envelope torque worth solving, as fractions of the design's peak torque.
    # None = the fixed 0.3 N m and 0.5 N m.
    torque_tolerance_frac: Optional[float] = None
    min_envelope_frac: Optional[float] = None


@dataclass
class Config:
    geom: Union[IPMGeometry, FSCWGeometry, IPM24Geometry, FSCW12Geometry] = field(default_factory=IPMGeometry)
    mat: Materials = field(default_factory=Materials)
    winding: Union[WindingPattern, FSCWWindingPattern, IPM24WindingPattern, FSCW12WindingPattern] = field(
        default_factory=WindingPattern)
    sweep: SweepGrid = field(default_factory=SweepGrid)
    solver: FEMMSolver = field(default_factory=FEMMSolver)
    limits: MachineLimits = field(default_factory=MachineLimits)
    grid: OperatingGrid = field(default_factory=OperatingGrid)
    motor_type: Literal["ipm", "fscw", "ipm24", "fscw12"] = "ipm"

    def __post_init__(self):
        if self.limits.R_s_ohm is None:
            from .losses import phase_resistance_ohm  # noqa: WPS433 (avoids an import cycle)
            self.limits.R_s_ohm = phase_resistance_ohm(self.geom, self.winding)


# Ratings of the 24-slot motor: 33.33 A rms per phase, 400 V DC bus.
IPM24_RATED_PEAK_A = 33.33 * np.sqrt(2.0)
IPM24_V_DC = 400.0


def ipm24_config(geom: Optional[IPM24Geometry] = None) -> Config:
    """Config of the 24-slot/4-pole IPM.

    The flux maps are sampled at zero, rated and twice rated current, and twice
    rated is the current limit. The voltage limit is V_DC/sqrt(3) (peak, per
    phase). The top speed is 6.2 times the design's base speed, so every map has
    the same split between constant torque and field weakening.
    """
    i1 = float(IPM24_RATED_PEAK_A)
    return Config(
        geom=geom or IPM24Geometry(),
        winding=IPM24WindingPattern(),
        sweep=SweepGrid(i_d_peak_A=(-2 * i1, -i1, 0.0), i_q_peak_A=(0.0, i1, 2 * i1)),
        limits=MachineLimits(I_max_peak_A=2 * i1, V_max_peak_V=float(IPM24_V_DC / np.sqrt(3.0)),
                             max_speed_over_base=6.2),
        grid=OperatingGrid(speed_fractions=(0.0, 0.02, 0.05, 0.16, 0.22, 0.32, 0.48, 0.70, 1.0),
                           n_torques=5, torque_tolerance_frac=0.005, min_envelope_frac=0.005),
        motor_type="ipm24",
    )


# Ratings of the 12-slot/10-pole motor: 300 A rms per phase, 450 V DC bus.
FSCW12_RATED_PEAK_A = 300.0 * np.sqrt(2.0)
FSCW12_V_DC = 450.0


def fscw12_config(geom: Optional[FSCW12Geometry] = None) -> Config:
    """Config of the 12-slot/10-pole surface-magnet motor, with the same rules as
    ipm24_config: flux maps at zero, rated and twice rated current, twice rated as the
    current limit, V_DC/sqrt(3) as the voltage limit, top speed 6.2 times the base
    speed (or the speed at which the torque reaches zero, if that comes first)."""
    i1 = float(FSCW12_RATED_PEAK_A)
    return Config(
        geom=geom or FSCW12Geometry(),
        winding=FSCW12WindingPattern(),
        sweep=SweepGrid(i_d_peak_A=(-2 * i1, -i1, 0.0), i_q_peak_A=(0.0, i1, 2 * i1)),
        limits=MachineLimits(I_max_peak_A=2 * i1, V_max_peak_V=float(FSCW12_V_DC / np.sqrt(3.0)),
                             max_speed_over_base=6.2),
        grid=OperatingGrid(speed_fractions=(0.0, 0.02, 0.05, 0.16, 0.22, 0.32, 0.48, 0.70, 1.0),
                           n_torques=5, torque_tolerance_frac=0.005, min_envelope_frac=0.005),
        motor_type="fscw12",
    )


def i_d_q_grid(sweep: SweepGrid) -> np.ndarray:
    """Return shape (N, 2) array of (i_d, i_q) peak-amp pairs."""
    pts = [(d, q) for d in sweep.i_d_peak_A for q in sweep.i_q_peak_A]
    return np.array(pts, dtype=float)
