"""
thesis_synrm_femm.py  -  FEMM port of the thesis SynRM (MagNet model) and its gate checks.

The thesis evaluated rotors of a 24-slot, 4-pole SynRM in MagNet with a transient
2-D solve with motion: 1800 rpm, 18 A rms, current advance 38 deg, 28 instants over
2.7777 ms (30 deg mechanical), average torque of the rotor x 4.  This script rebuilds
the same machine in FEMM from the geometry read out of the MagNet files
(thesis_synrm_spec.json) and replaces the transient solve with one magnetostatic
solve per instant: the rotor is turned with FEMM's anti-periodic air-gap element
and the three phase currents take their values at that instant.

Gate checks (no optimisation here):
  igte_ps      grid design with the printed-silicon rotor edge; MagNet's own torque
               curve for this rotor is stored in the spec (mean 3.317 N m)
  thesis_opt   the thesis optimum layout, all M-19 (thesis 3.35 to 3.40 N m)
  conventional the single-barrier rotor (thesis 2.5 N m)
The first case is also solved with the rotation reversed, to fix the sign
convention against MagNet's curve.

Usage:  python thesis_synrm_femm.py --out <run folder> [--cases igte_ps,thesis_opt,conventional]
Needs:  the femm module used by the book's C4 code, numpy.  One FEMM process at a time.
"""
import argparse, hashlib, json, math, os, platform, shutil, sys, time
from datetime import datetime, timezone
import numpy as np
import femm

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, 'thesis_synrm_spec.json')))

DEPTH_MM = SPEC['machine']['stack_mm']
TURNS = SPEC['winding']['turns_per_slot']
IPK = SPEC['winding']['peak_A']
RPM = SPEC['transient_settings']['rpm']
F_EL = RPM / 60.0 * SPEC['machine']['poles'] / 2.0              # 60 Hz
DEG_PER_S = RPM * 360.0 / 60.0                                   # 10,800 deg/s
TIMES = SPEC['reference_layouts']['igte2020_printed_silicon']['magnet_time_s']
TIMES = [0.0] + [t for t in TIMES if t > 0]                       # 28 instants, 0 .. 2.7777 ms
ADVANCE = SPEC['transient_settings']['advance_deg']
STEEL, PSI = 'M19_26Ga_MagNet', 'PrintedSi_MagNet'
GAP = 'AGE'
G_ROTOR, G_STATOR, G_COIL = 1, 2, 3


# ---------------------------------------------------------------- geometry helpers
def _draw_edge(v, e, maxseg):
    a, b = v[e[0] - 1], v[e[1] - 1]
    if e[2] == 0:
        femm.mi_drawline(a[0], a[1], b[0], b[1])
        return
    if e[2] < 0:                                     # clockwise from a to b = ccw from b to a
        a, b = b, a
    c = v[abs(e[2]) - 1]
    n = int(math.ceil(e[3] / 90.0 - 1e-9))           # FEMM arcs must stay at or under 180 deg
    r = math.hypot(a[0] - c[0], a[1] - c[1])
    t0 = math.atan2(a[1] - c[1], a[0] - c[0])
    pts = [a] + [(c[0] + r * math.cos(t0 + math.radians(e[3]) * k / n),
                  c[1] + r * math.sin(t0 + math.radians(e[3]) * k / n)) for k in range(1, n)] + [b]
    for p, q in zip(pts[:-1], pts[1:]):
        femm.mi_drawarc(p[0], p[1], q[0], q[1], e[3] / n, maxseg)


def _draw_poly(p, maxseg=1.0):
    for e in p['edges']:
        _draw_edge(p['verts_mm'], e, maxseg)


def _arc90(r, maxseg):
    femm.mi_drawarc(r, 0.0, 0.0, r, 90.0, maxseg)


def _pol(r, deg):
    t = math.radians(deg)
    return r * math.cos(t), r * math.sin(t)


def full_grid(g6):
    """MATLAB 6x6 grid (1 iron, 0 air) -> 7x12 component grid (row 0 = shaft ring, always iron)."""
    B = np.rot90(np.array(g6), 3)
    F = np.ones((7, 12), int)
    for r in range(6):
        for c in range(6):
            F[r + 1, c] = B[r, c]
            F[r + 1, 11 - c] = B[r, c]
    return F


def _materials(log):
    femm.mi_getmaterial('Air')
    femm.mi_addmaterial('Coil', 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
    ok = True
    try:
        for name, key, drop_first in [(STEEL, 'M-19 26 Ga', False), (PSI, 'Printed_Silicon', True)]:
            femm.mi_addmaterial(name, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
            pts = SPEC['materials_BH_H_Apm_B_T'][key]
            for h, b in pts:
                if b <= 0:                           # FEMM adds (0, 0) itself; Printed_Silicon's
                    continue                         # (121 A/m, 0 T) offset point is dropped
                femm.mi_addbhpoint(name, b, h)
    except Exception as exc:                         # femm module without mi_addbhpoint
        ok = False
        log(f'custom B-H failed ({exc}); falling back to library M-19 14 mil for both steels')
    return ok


def build(case, fem_path, log):
    """Draw the quarter machine for one case and save it as fem_path."""
    rotor_kind = 'conventional' if case == 'conventional' else 'grid'
    reg = SPEC['femm_regions'][rotor_kind]
    femm.newdocument(0)
    femm.mi_probdef(0, 'millimeters', 'planar', 1e-8, DEPTH_MM, 30)
    custom = _materials(log)
    steel = STEEL if custom else 'M-19 14 mil'
    psi = PSI if custom else 'M-19 14 mil'
    if not custom:
        femm.mi_getmaterial('M-19 14 mil')
    for ph in 'ABC':
        femm.mi_addcircprop(ph, 0.0, 1)
    femm.mi_addboundprop('A=0', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    femm.mi_addboundprop(GAP, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0)

    # stator outline (iron with open slots) and the six coil sides, as in MagNet
    _draw_poly(SPEC['stator'], 1.0)
    for s in SPEC['winding']['slots']:
        _draw_poly(s, 1.0)
    # thin air layers and the air-gap element arcs
    for r, ms in [(27.5, 0.5), (27.625, 0.25), (27.875, 0.25), (78.4, 2.0), (8.0, 1.0)]:
        _arc90(r, ms)
    # rotor
    if rotor_kind == 'grid':
        R = SPEC['rotor_grid']['rows_r_mm']
        C = SPEC['rotor_grid']['cols_deg']
        for r in R[1:]:
            _arc90(r, 1.0)
        for c in C[1:-1]:
            femm.mi_drawline(*_pol(R[0], c), *_pol(R[-1], c))
    else:
        _draw_poly(SPEC['conventional_barrier'], 1.0)
    # 0 and 90 degree boundary lines (split by every arc that meets them)
    femm.mi_drawline(8.0, 0.0, 78.4, 0.0)
    femm.mi_drawline(0.0, 8.0, 0.0, 78.4)

    # boundaries: A=0 inside (r=8) and outside (r=78.4); air-gap element; anti-periodic pairs
    for r in (8.0, 78.4):
        femm.mi_selectarcsegment(*_pol(r, 45.0))
        femm.mi_setarcsegmentprop(1.0, 'A=0', 0, 0)
        femm.mi_clearselected()
    for r in (27.625, 27.875):
        femm.mi_selectarcsegment(*_pol(r, 45.0))
        femm.mi_setarcsegmentprop(0.25, GAP, 0, 0)
        femm.mi_clearselected()
    radii = reg['radii_on_0_and_90']
    for k, (r1, r2) in enumerate(zip(radii[:-1], radii[1:])):
        name = f'APer{k + 1:02d}'
        femm.mi_addboundprop(name, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0)
        rm = 0.5 * (r1 + r2)
        femm.mi_selectsegment(rm, 0.0)
        femm.mi_selectsegment(0.0, rm)
        femm.mi_setsegmentprop(name, 0, 1, 0, 0)
        femm.mi_clearselected()

    # one label per region
    layout = None
    if case == 'igte_ps':
        layout = full_grid(SPEC['reference_layouts']['igte2020_printed_silicon']['grid6x6_matlab'])
    elif case == 'thesis_opt':
        layout = full_grid(SPEC['reference_layouts']['igte2020_m19_thesis_optimum']['grid6x6_matlab'])
    edge_mat = psi if case == 'igte_ps' else steel
    for lab in reg['labels']:
        x, y, role = lab['x'], lab['y'], lab['role']
        femm.mi_addblocklabel(x, y)
        femm.mi_selectlabel(x, y)
        kind = role[0]
        if kind == 'gap':
            femm.mi_setblockprop('<No Mesh>', 1, 0, '<None>', 0, 0, 0)
        elif kind in ('airbox', 'stator_air'):
            femm.mi_setblockprop('Air', 1, 0, '<None>', 0, G_STATOR, 0)
        elif kind == 'rotor_air':
            femm.mi_setblockprop('Air', 1, 0, '<None>', 0, G_ROTOR, 0)
        elif kind == 'stator_iron':
            femm.mi_setblockprop(steel, 1, 0, '<None>', 0, G_STATOR, 0)
        elif kind == 'coil':
            slot = next(s for s in SPEC['winding']['slots'] if s['name'] == role[1])
            femm.mi_setblockprop('Coil', 1, 0, slot['phase'], 0, G_COIL, slot['sign'] * TURNS)
        elif kind == 'rotor_edge':
            femm.mi_setblockprop(edge_mat, 1, 0, '<None>', 0, G_ROTOR, 0)
        elif kind == 'rotor_iron':
            femm.mi_setblockprop(steel, 1, 0, '<None>', 0, G_ROTOR, 0)
        elif kind == 'barrier':
            femm.mi_setblockprop('Air', 1, 0, '<None>', 0, G_ROTOR, 0)
        elif kind == 'cell':
            iron = layout[role[1], role[2]] == 1
            femm.mi_setblockprop(steel if iron else 'Air', 1, 0, '<None>', 0, G_ROTOR, 0)
        femm.mi_clearselected()
    femm.mi_saveas(fem_path.replace('\\', '/'))
    return {'custom_BH': custom, 'steel': steel, 'rotor_edge': edge_mat,
            'layout_7x12': None if layout is None else layout.tolist()}


def phase_currents(t):
    """MagNet SIN sources: I = Ipk sin(2 pi f t + phase); phase A = 38 + 180 deg, B = A-120, C = A-240."""
    a = math.radians(ADVANCE + 180.0)
    w = 2 * math.pi * F_EL * t
    return {'A': IPK * math.sin(w + a),
            'B': IPK * math.sin(w + a - 2 * math.pi / 3),
            'C': IPK * math.sin(w + a - 4 * math.pi / 3)}


def sweep(fem_path, tmp_path, rot_sign, log, n_steps=None):
    rows = []
    for k, t in enumerate(TIMES[:n_steps]):
        theta = rot_sign * DEG_PER_S * t
        cur = phase_currents(t)
        for ph in 'ABC':
            femm.mi_modifycircprop(ph, 1, cur[ph])
        femm.mi_modifyboundprop(GAP, 10, theta)
        femm.mi_saveas(tmp_path.replace('\\', '/'))
        t0 = time.time()
        femm.mi_analyse(0)
        femm.mi_loadsolution()
        if k == 0:                                    # keep the field at t = 0 for figures
            shutil.copyfile(tmp_path[:-4] + '.ans', fem_path[:-4] + '_t0.ans')
        tq = femm.mo_gapintegral(GAP, 0)              # whole-machine torque, N m
        tq = float(tq[0] if isinstance(tq, (list, tuple)) else tq)
        femm.mo_close()
        rows.append({'k': k, 't_s': t, 'rotor_deg': theta, **{f'i{p}': cur[p] for p in 'ABC'},
                     'torque_Nm': tq, 'solve_s': round(time.time() - t0, 2)})
        log(f'  step {k:2d} t={t*1e3:6.3f} ms rotor={theta:7.3f} deg  T={tq:8.4f} N m')
    femm.mi_modifyboundprop(GAP, 10, 0.0)
    femm.mi_saveas(fem_path.replace('\\', '/'))      # leave the case file at rotor 0
    return rows


def stats(rows, ref=None):
    T = np.array([r['torque_Nm'] for r in rows])
    n = len(T)
    if ref is not None:
        ref = list(ref)[:n]
    out = {'n_steps': n, 'mean_28': float(T.mean()), 'min': float(T.min()), 'max': float(T.max()),
           'ripple_pct': float((T.max() - T.min()) / abs(T.mean()) * 100) if T.mean() else None,
           'mean_first_14_one_slot_pitch': float(T[:14].mean()),
           'mean_every_2nd': float(T[::2].mean()), 'mean_every_4th': float(T[::4].mean())}
    if ref is not None:
        ref = np.array(ref)
        out['magnet_mean'] = float(ref.mean())
        out['diff_pct_vs_magnet'] = float((T.mean() - ref.mean()) / ref.mean() * 100)
        out['corr_vs_magnet'] = float(np.corrcoef(T, ref)[0, 1])
        out['rms_diff_Nm'] = float(np.sqrt(np.mean((T - ref) ** 2)))
    return out


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', default='igte_ps,thesis_opt,conventional')
    ap.add_argument('--no-sign-check', action='store_true')
    ap.add_argument('--steps', type=int, default=None, help='smoke test: only the first N instants')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, 'log.txt'), 'a')

    def log(msg):
        line = f'{datetime.now(timezone.utc).strftime("%H:%M:%S")} {msg}'
        print(line, flush=True)
        logf.write(line + '\n'); logf.flush()

    res = {'script_sha256': sha(os.path.abspath(__file__)),
           'spec_sha256': sha(os.path.join(HERE, 'thesis_synrm_spec.json')),
           'started_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
           'settings': {'rpm': RPM, 'f_el_Hz': F_EL, 'Ipk_A': IPK, 'turns_per_slot': TURNS,
                        'advance_deg': ADVANCE, 'depth_mm': DEPTH_MM, 'n_steps': len(TIMES)},
           'cases': {}}
    ref_ps = SPEC['reference_layouts']['igte2020_printed_silicon']['magnet_torque_Nm_x4']
    refs = {'igte_ps': ref_ps, 'thesis_opt': None, 'conventional': None}
    plan = []
    for c in a.cases.split(','):
        plan.append((c, +1))
        if c == 'igte_ps' and not a.no_sign_check:
            plan.append((c, -1))
    sign = +1
    for case, s in plan:
        run_sign = s if case == 'igte_ps' else sign
        tag = f'{case}_{"pos" if run_sign > 0 else "neg"}'
        fem = os.path.abspath(os.path.join(a.out, f'{tag}.fem'))
        tmp = os.path.abspath(os.path.join(a.out, f'_tmp_{tag}.fem'))
        log(f'case {tag}: build')
        femm.openfemm(1)
        info = build(case, fem, log)
        log(f'case {tag}: sweep {len(TIMES[:a.steps])} instants, rotation sign {run_sign:+d}')
        rows = sweep(fem, tmp, run_sign, log, a.steps)
        femm.closefemm()
        time.sleep(5)                                 # FEMM 5 needs the old instance gone
        st = stats(rows, refs.get(case))
        res['cases'][tag] = {**info, 'rotation_sign': run_sign, 'steps': rows, 'stats': st}
        log(f'case {tag}: mean {st["mean_28"]:.4f} N m' +
            (f'  MagNet {st["magnet_mean"]:.4f}  diff {st["diff_pct_vs_magnet"]:+.2f}%  corr {st["corr_vs_magnet"]:.3f}'
             if 'magnet_mean' in st else ''))
        if case == 'igte_ps' and s == -1:
            p = res['cases']['igte_ps_pos']['stats']; n = st
            sign = +1 if abs(p['diff_pct_vs_magnet']) <= abs(n['diff_pct_vs_magnet']) else -1
            res['chosen_rotation_sign'] = sign
            log(f'rotation sign chosen from MagNet match: {sign:+d}')
        for f in os.listdir(a.out):
            if f.startswith('_tmp_'):
                os.remove(os.path.join(a.out, f))
        json.dump(res, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    res['finished_utc'] = datetime.now(timezone.utc).isoformat()
    json.dump(res, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    with open(os.path.join(a.out, 'MANIFEST.sha256'), 'w') as m:
        for f in sorted(os.listdir(a.out)):
            if f != 'MANIFEST.sha256':
                m.write(f'{sha(os.path.join(a.out, f))}  {f}\n')
    log('done')


if __name__ == '__main__':
    main()
