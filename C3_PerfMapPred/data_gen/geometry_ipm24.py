"""24-slot / 4-pole interior-PM motor for FEMM: one flat bar magnet per pole with
an angled air pocket at each end, parallel-sided teeth with tooth tips.

The dimensions are those of config.IPM24Geometry. The outline of one slot and of
one pole is computed in a local frame (slot_local, pole_local), then copied
around the machine.

Public entry point:
    build_ipm24(cfg, fem_path) -> None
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

from .config import Config, IPM24Geometry


log = logging.getLogger(__name__)

ARC_SEGMENT_DEG = 2.0      # largest arc segment in the mesh
GAP_LAYERS = 2.0           # mesh size in the air gap = gap / GAP_LAYERS (at most air_gap_mesh_mm); 5 changes the torque by < 0.5 %


def rot(points, deg: float) -> np.ndarray:
    """Points (n, 2) turned counter-clockwise by deg about the origin."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.atleast_2d(np.asarray(points, float)) @ np.array([[c, s], [-s, c]])


def polar(r: float, deg: float) -> np.ndarray:
    return np.array([r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))])


def _line_circle(p0, e, R: float) -> np.ndarray:
    """Point p0 + s*e (s > 0, |e| = 1) on the circle of radius R about the origin."""
    b = float(np.dot(p0, e))
    c = float(np.dot(p0, p0)) - R * R
    disc = b * b - c
    if disc <= 0:
        raise ValueError("air pocket does not reach the rotor surface")
    return p0 + (-b + math.sqrt(disc)) * e


def slot_local(g: IPM24Geometry) -> Dict[str, np.ndarray]:
    """Corner points of one slot on its y > 0 side, slot axis along +x."""
    half_pitch = math.radians(180.0 / g.num_slots)
    d = np.array([math.cos(half_pitch), math.sin(half_pitch)])      # centreline of the next tooth
    n = np.array([math.sin(half_pitch), -math.cos(half_pitch)])     # from that tooth towards the slot axis
    w = g.tooth_width / 2.0

    def tooth_side(r):
        return w * n + math.sqrt(r * r - w * w) * d

    ho = g.slot_opening / 2.0
    top, bottom = tooth_side(g.R_slot_top), tooth_side(g.R_slot_bottom)
    return dict(bore=np.array([math.sqrt(g.R_stator_bore ** 2 - ho ** 2), ho]),
                neck=np.array([top[0], ho]), top=top, bottom=bottom)


def _pocket(g: IPM24Geometry, centre_offset: float) -> Dict[str, np.ndarray]:
    """Points of the air pocket on the +v side of a pole whose axis is +u.

    centre_offset is the distance from the pocket's tip (on its centre line) to the
    line between two poles.
    """
    h = g.magnet_thickness / 2.0
    u_out = g.R_rotor_outer - g.magnet_inset
    uc = u_out - h
    R_tip = g.R_rotor_outer - g.bridge
    x = math.radians(g.barrier_angle_deg)
    e = np.array([math.sin(x), math.cos(x)])                 # along the pocket, outwards
    m = np.array([math.cos(x), -math.sin(x)])                # across it, towards the pole's axis
    alpha = math.pi / g.num_poles - math.asin(centre_offset / R_tip)
    tip = R_tip * np.array([math.cos(alpha), math.sin(alpha)])
    s = (tip[0] - uc) / e[0]
    if s <= 0:
        raise ValueError("no room for the air pocket between the magnet's line and the rotor surface")
    vb = tip[1] - s * e[1]                                    # where the channel meets the magnet's line
    k = h * math.tan(x / 2.0)
    C = np.array([uc, vb])
    return dict(PA=np.array([u_out - 2.0 * h, vb + k]), PB=np.array([u_out, vb - k]),
                EA=_line_circle(C - h * m, e, R_tip), EB=_line_circle(C + h * m, e, R_tip))


def web_mm(g: IPM24Geometry, pocket: Dict[str, np.ndarray]) -> float:
    """Smallest distance from a pocket to the line between its pole and the next."""
    half_pole = math.pi / g.num_poles
    return min(p[0] * math.sin(half_pole) - p[1] * math.cos(half_pole) for p in pocket.values())


def pole_local(g: IPM24Geometry) -> Dict[str, np.ndarray]:
    """One pole with its axis along +u. Returns the magnet's corners and the points
    of the air pocket on the +v side.

    The pocket is a channel as thick as the magnet. It ends one bridge below the
    rotor surface, runs back at barrier_angle_deg to the magnet's own line, and then
    along that line to the magnet's end. It is placed so that its closest point is
    half_web away from the line between two poles. Raises ValueError if this does
    not fit.
    """
    lo, hi = 0.0, 0.7 * (g.R_rotor_outer - g.bridge)
    for _ in range(60):                                       # web_mm grows with the offset
        mid = (lo + hi) / 2.0
        try:
            too_close = web_mm(g, _pocket(g, mid)) < g.half_web
        except ValueError:
            too_close = False
        lo, hi = (mid, hi) if too_close else (lo, mid)
    pocket = _pocket(g, hi)
    a, h = g.magnet_half_width, g.magnet_thickness / 2.0
    u_out = g.R_rotor_outer - g.magnet_inset
    u_in = u_out - g.magnet_thickness
    if min(pocket["PA"][1], pocket["PB"][1]) <= a + 0.2:
        raise ValueError("no room for the air pocket between the magnet's end and the next pole")
    return dict(
        magnet=np.array([[u_in, -a], [u_out, -a], [u_out, a], [u_in, a]]),
        M1=np.array([u_in, a]), M2=np.array([u_out, a]), **pocket,
        label=np.array([u_out - h, (a + pocket["PB"][1]) / 2.0]),
    )


def build_ipm24(cfg: Config, fem_path: str) -> None:
    """Build the model and save it to `fem_path`. Leaves FEMM open."""
    import femm  # noqa: WPS433  (as in geometry_ipm: the module imports without FEMM)
    g: IPM24Geometry = cfg.geom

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
    slots = [{n: (rot(p, k * pitch)[0], rot(p * mirror, k * pitch)[0]) for n, p in sl.items()}
             for k in range(g.num_slots)]
    for P in slots:
        for pair in P.values():
            node(pair[0])
            node(pair[1])
    r_mid = (g.R_slot_top + g.R_slot_bottom) / 2.0
    for k, P in enumerate(slots):
        for i in (0, 1):
            seg(P["bore"][i], P["neck"][i])
            seg(P["neck"][i], P["top"][i])
            seg(P["top"][i], P["bottom"][i])
        seg(P["neck"][0], P["neck"][1])                                    # copper ends here; the opening is air
        arc(P["bottom"][1], P["bottom"][0])
        arc(P["bore"][0], slots[(k + 1) % g.num_slots]["bore"][1])         # tooth face
        label(polar(r_mid, k * pitch), cfg.mat.winding, 1, f"phase_{cfg.winding.phases[k]}",
              0.0, cfg.winding.polarities[k] * g.turns_per_slot)
    label(polar((g.R_slot_bottom + g.R_stator_outer) / 2.0, 0.0), cfg.mat.stator_steel, 1)

    # Rotor (group 2): surface, shaft hole, magnets, pockets.
    for R in (g.R_rotor_outer, g.R_rotor_inner):
        for a0 in (0.0, 180.0):
            p, q = polar(R, a0 + g.rotor_offset_deg), polar(R, a0 + 180.0 + g.rotor_offset_deg)
            node(p)
            node(q)
            arc(p, q)
    pl = pole_local(g)
    u_in, u_out = pl["magnet"][0][0], pl["magnet"][1][0]
    for k in range(g.num_poles):
        ang = g.rotor_offset_deg + k * 360.0 / g.num_poles
        corners = rot(pl["magnet"], ang)
        for q in corners:
            node(q)
        for i in range(4):
            seg(corners[i], corners[(i + 1) % 4])
        for sign in (1.0, -1.0):
            side = np.array([1.0, sign])
            P = {n: rot(pl[n] * side, ang)[0] for n in ("M1", "M2", "PA", "PB", "EA", "EB")}
            for q in P.values():
                node(q)
            seg(P["M1"], P["PA"])
            seg(P["PA"], P["EA"])
            seg(P["M2"], P["PB"])
            seg(P["PB"], P["EB"])
            arc(P["EB"], P["EA"]) if sign > 0 else arc(P["EA"], P["EB"])
            label(rot(pl["label"] * side, ang)[0], "Air", 2)
        # Magnetised through its thickness: north poles at k = 0, 2.
        label(polar((u_in + u_out) / 2.0, ang), cfg.mat.magnet_name, 2, magdir=ang if k % 2 == 0 else ang + 180.0)
    label(polar((g.R_rotor_inner + u_in) / 2.0, g.rotor_offset_deg), cfg.mat.rotor_steel, 2)
    label((0.0, 0.0), "Air", 0)
    gap_mesh = min(cfg.solver.air_gap_mesh_mm, g.air_gap / GAP_LAYERS)
    label(polar((g.R_rotor_outer + g.R_stator_bore) / 2.0, 0.0), "Air", 0, mesh=gap_mesh)

    femm.mi_saveas(fem_path)
    log.info("Saved geometry to %s (rotor %.1f mm, gap %.2f mm, stack %.1f mm)",
             fem_path, g.R_rotor_outer, g.air_gap, g.stack_length_mm)
