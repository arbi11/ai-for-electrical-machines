"""12-slot / 10-pole surface-magnet motor for FEMM: concentrated double-layer
winding, parallel-sided teeth with tooth tips, flat-bottomed magnets whose outer
face follows the rotor's circle.

The dimensions are those of config.FSCW12Geometry. The outline of one slot is
computed in a local frame (slot_local), that of one magnet in magnet_local, then
copied around the machine.

Public entry point:
    build_fscw12(cfg, fem_path) -> None
        Same contract as geometry_ipm.build_ipm: opens FEMM, draws the model,
        saves it to `fem_path` and leaves it open.

FEMM joins a new line to the NEAREST existing node, so every node is added
before any line or arc that could reach past it.
"""

from __future__ import annotations
import logging
import math
from typing import Dict

import numpy as np

from .config import Config, FSCW12Geometry
from .geometry_ipm24 import ARC_SEGMENT_DEG, GAP_LAYERS, polar, rot


log = logging.getLogger(__name__)


def slot_local(g: FSCW12Geometry) -> Dict[str, np.ndarray]:
    """Corner points of one slot on its y > 0 side, slot axis along +x.

    bore, neck: the slot opening. shoulder: where the underside of the tooth tip,
    inclined at shoulder_angle_deg, meets the tooth's side. mid: the line between
    the two winding layers, which have equal areas. bottom: slot bottom.
    Raises ValueError if the parts do not fit.
    """
    half_pitch = math.radians(180.0 / g.num_slots)
    d = np.array([math.cos(half_pitch), math.sin(half_pitch)])      # centreline of the next tooth
    n = np.array([math.sin(half_pitch), -math.cos(half_pitch)])     # from that tooth towards the slot axis
    side0 = g.tooth_width / 2.0 * n                                 # the tooth's side: side0 + s * d
    ho = g.slot_opening / 2.0

    bore = np.array([math.sqrt(g.R_stator_bore ** 2 - ho ** 2), ho])
    neck = np.array([bore[0] + g.tooth_tip_depth, ho])
    e = np.array([math.tan(math.radians(g.shoulder_angle_deg)), 1.0])
    s, t = np.linalg.solve(np.array([[d[0], -e[0]], [d[1], -e[1]]]), neck - side0)
    if t <= 0.2:
        raise ValueError("teeth leave no room for the slot opening")
    shoulder = side0 + s * d
    bottom = side0 + math.sqrt(g.R_slot_bottom ** 2 - (g.tooth_width / 2.0) ** 2) * d
    if bottom[0] - shoulder[0] < 3.0:
        raise ValueError("slot too shallow")

    # Line x = const that halves the copper area (neck line to slot bottom).
    def width(x):                                                   # half width of the copper at x
        w = side0[1] + (x - side0[0]) / d[0] * d[1]
        w = np.where(x < shoulder[0], ho + (x - neck[0]) / e[0], w)
        return np.where(x > bottom[0], np.sqrt(np.maximum(g.R_slot_bottom ** 2 - x ** 2, 0.0)), w)
    x = np.linspace(neck[0], g.R_slot_bottom, 4001)
    area = np.concatenate([[0.0], np.cumsum((width(x)[1:] + width(x)[:-1]) / 2.0 * np.diff(x))])
    xm = float(np.interp(area[-1] / 2.0, area, x))
    if not shoulder[0] + 0.5 < xm < bottom[0] - 0.5:
        raise ValueError("no room for two winding layers")
    mid = side0 + (xm - side0[0]) / d[0] * d
    return dict(bore=bore, neck=neck, shoulder=shoulder, mid=mid, bottom=bottom,
                copper_area=np.array(2.0 * area[-1]))


def magnet_local(g: FSCW12Geometry) -> Dict[str, np.ndarray]:
    """Corners of one magnet on its v > 0 side, magnet axis along +u.

    The magnet sits on a flat of the rotor iron, has parallel sides, and its outer
    face is an arc of the rotor's circle. Raises ValueError if neighbouring magnets
    would come closer than magnet_gap or the sides would vanish.
    """
    a = g.magnet_width / 2.0
    u_in = g.R_rotor_outer - g.magnet_thickness
    if a >= g.R_rotor_outer:
        raise ValueError("magnet wider than the rotor")
    u_out = math.sqrt(g.R_rotor_outer ** 2 - a ** 2)
    if u_out - u_in < 1.0:
        raise ValueError("magnet too wide: no side left at its edge")
    half_pole = math.pi / g.num_poles
    gap = 2.0 * (u_in * math.sin(half_pole) - a * math.cos(half_pole))
    if gap < g.magnet_gap:
        raise ValueError("neighbouring magnets too close")
    return dict(inner=np.array([u_in, a]), outer=np.array([u_out, a]))


def build_fscw12(cfg: Config, fem_path: str) -> None:
    """Build the model and save it to `fem_path`. Leaves FEMM open."""
    import femm  # noqa: WPS433  (as in geometry_ipm: the module imports without FEMM)
    g: FSCW12Geometry = cfg.geom

    def node(p):
        femm.mi_addnode(float(p[0]), float(p[1]))

    def seg(p, q):
        femm.mi_addsegment(float(p[0]), float(p[1]), float(q[0]), float(q[1]))

    def arc(p, q):      # counter-clockwise about the origin from p to q
        ang = math.degrees(math.atan2(q[1], q[0]) - math.atan2(p[1], p[0])) % 360.0
        femm.mi_addarc(float(p[0]), float(p[1]), float(q[0]), float(q[1]), ang, ARC_SEGMENT_DEG)

    def label(p, material, group, circuit="<None>", magdir=0.0, turns=0, mesh=0.0):
        x, y = float(p[0]), float(p[1])
        femm.mi_addblocklabel(x, y)
        femm.mi_selectlabel(x, y)
        femm.mi_setblockprop(material, 0 if mesh else 1, mesh, circuit, magdir, group, turns)
        femm.mi_clearselected()

    femm.openfemm(1 if cfg.solver.hide_window else 0)
    femm.newdocument(cfg.solver.problem_type)
    femm.mi_probdef(0, cfg.solver.units, cfg.solver.symmetry, cfg.solver.precision,
                    g.stack_length_mm, cfg.solver.min_angle_deg)
    for material in {"Air", cfg.mat.stator_steel, cfg.mat.rotor_steel, cfg.mat.winding}:
        femm.mi_getmaterial(material)
    femm.mi_addmaterial(cfg.mat.magnet_name, cfg.mat.magnet_mu_r, cfg.mat.magnet_mu_r, cfg.mat.magnet_Hc_Am,
                        0, 0, 0, 0, 1, 0, 0, 0, 1, 0)
    femm.mi_addboundprop("ZeroA", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    for ph in ("A", "B", "C"):
        femm.mi_addcircprop(f"phase_{ph}", 0.0, 1)

    # Stator: outer surface (no flux leaves the machine), slots, bore.
    for a0 in (0.0, 180.0):
        p, q = polar(g.R_stator_outer, a0), polar(g.R_stator_outer, a0 + 180.0)
        node(p)
        node(q)
        arc(p, q)
        mid = polar(g.R_stator_outer, a0 + 90.0)
        femm.mi_selectarcsegment(float(mid[0]), float(mid[1]))
        femm.mi_setarcsegmentprop(ARC_SEGMENT_DEG, "ZeroA", 0, 1)
        femm.mi_clearselected()
    pitch = 360.0 / g.num_slots
    sl, mirror = slot_local(g), np.array([1.0, -1.0])
    names = ("bore", "neck", "shoulder", "mid", "bottom")
    slots = [{n: (rot(sl[n], k * pitch)[0], rot(sl[n] * mirror, k * pitch)[0]) for n in names}
             for k in range(g.num_slots)]
    for P in slots:
        for pair in P.values():
            node(pair[0])
            node(pair[1])
    w = cfg.winding
    r_inner = (sl["shoulder"][0] + sl["mid"][0]) / 2.0
    r_outer = (sl["mid"][0] + sl["bottom"][0]) / 2.0
    for k, P in enumerate(slots):
        for i in (0, 1):
            for m, n in zip(names[:-1], names[1:]):
                seg(P[m][i], P[n][i])
        seg(P["neck"][0], P["neck"][1])                                    # copper ends here; the opening is air
        seg(P["mid"][0], P["mid"][1])                                      # between the two layers
        arc(P["bottom"][1], P["bottom"][0])
        arc(P["bore"][0], slots[(k + 1) % g.num_slots]["bore"][1])         # tooth face
        # The coil of tooth k (between slots k and k + 1) returns in the layer next to
        # the opening of slot k and goes in the layer at the bottom of slot k + 1.
        prev = (k - 1) % g.num_slots
        label(polar(r_inner, k * pitch), cfg.mat.winding, 1, f"phase_{w.tooth_phases[k]}",
              0.0, -w.tooth_polarities[k] * g.turns_per_coil)
        label(polar(r_outer, k * pitch), cfg.mat.winding, 1, f"phase_{w.tooth_phases[prev]}",
              0.0, w.tooth_polarities[prev] * g.turns_per_coil)
    label(polar((g.R_slot_bottom + g.R_stator_outer) / 2.0, 0.0), cfg.mat.stator_steel, 1)

    # Rotor (group 2): iron with one flat per magnet, magnets, shaft hole.
    ml = magnet_local(g)
    poles = []
    for k in range(g.num_poles):
        ang = g.rotor_offset_deg + k * 360.0 / g.num_poles
        poles.append({n: (rot(p, ang)[0], rot(p * mirror, ang)[0]) for n, p in ml.items()})
        for pair in poles[-1].values():
            node(pair[0])
            node(pair[1])
    for a0 in (0.0, 180.0):
        p, q = polar(g.R_rotor_inner, a0 + g.rotor_offset_deg), polar(g.R_rotor_inner, a0 + 180.0 + g.rotor_offset_deg)
        node(p)
        node(q)
        arc(p, q)
    for k, P in enumerate(poles):
        ang = g.rotor_offset_deg + k * 360.0 / g.num_poles
        seg(P["inner"][0], P["inner"][1])
        seg(P["inner"][0], P["outer"][0])
        seg(P["inner"][1], P["outer"][1])
        arc(P["outer"][1], P["outer"][0])
        seg(P["inner"][0], poles[(k + 1) % g.num_poles]["inner"][1])       # iron between two magnets
        # Magnetised through its thickness: north poles at even k.
        label(polar(g.R_rotor_outer - g.magnet_thickness / 2.0, ang), cfg.mat.magnet_name, 2,
              magdir=ang if k % 2 == 0 else ang + 180.0)
    label(polar((g.R_rotor_inner + ml["inner"][0]) / 2.0, g.rotor_offset_deg), cfg.mat.rotor_steel, 2)
    label((0.0, 0.0), "Air", 0)
    gap_mesh = min(cfg.solver.air_gap_mesh_mm, g.air_gap / GAP_LAYERS)
    label(polar((g.R_rotor_outer + g.R_stator_bore) / 2.0, 0.0), "Air", 0, mesh=gap_mesh)

    femm.mi_saveas(fem_path)
    log.info("Saved geometry to %s (rotor %.1f mm, gap %.2f mm, stack %.1f mm)",
             fem_path, g.R_rotor_outer, g.air_gap, g.stack_length_mm)
