"""
thesis_synrm_opt.py  -  the thesis SynRM rotor search (SeqTO-v1, carve-the-air worm) on the FEMM model
of thesis_synrm_femm.py.  New code beside the book code; nothing in the book is changed.

Ports of the thesis code (Drive Notes_G/Thesis/Results_n_Files):
  GA  IGTE_worm_GA - Original/steps_worm.m, worm_move.m, Cal_Obj_fn.m: move decoding (0 up, 1 down,
      2 right, 3 left), the iron column the worm cannot carve, the free lane beside the grid, the air-cell
      limits 10..18 with penalty y1 + y2 outside them, objective -T_avg (minimised).
      Settings from the thesis SynRM GA table: m = 25 moves, population 50 (job ga50) and 25 (job ga25),
      stall 25 (--stall; Saman 2026-12-10 asked for a shorter stall), at most 100 generations (GA_algo.m nGen).  The GA loop is the one of the book's
      C4 ga_cCore.py (DEAP: tournament 3, two-point crossover 0.8, uniform integer mutation 0.2 with
      gene rate max(0.02, 1/m), 5 elites, stop after `stall` generations without improvement); the
      C-core-only parts of that runner (biased first moves, a seeded sweep individual) are left out.
  QL  IGTE_worm_TD/env_Worm_SRM_5X5.py, QL_SRM_5X5.py, constants_SRM.py: tabular Q-learning, 100 episodes,
      learning rate 0.8, gamma 0.95, epsilon 1 -> 0.1 (decay 0.05 per episode), exploration weighted by
      the min-max normalised Q-values, visit-count-averaged update, 15 moves per episode, episode also ends
      above 15 air cells, reward 100 x torque gain, -3 for a wall, -2 for re-entering air, greedy play after
      every 5th episode.  MagNet calls replaced by FEMM calls; nothing else changed.
Both start from a solid M-19 rotor (rotor edge M-19 too, as the thesis M-19 case) with the worm at
grid cell (0, 3), and both map the 6 x 6 worm grid to the MagNet components through rot90(., 3) and the
mirror about the pole axis (thesis_synrm_femm.full_grid).

Score of a layout: mean torque over 7 of the 28 MagNet instants (every 4th, rotor 0 to 27 deg mech).
The gate run (_runs/c4_thesis_redo/gate_2026-12-10_064348) showed this within 0.5% of the 28-instant
mean on all three gate rotors.  The best layouts are re-solved at all 28 instants at the end.
A layout already solved is taken from the cache (a FEMM solve is deterministic), so a repeated layout
costs no new solve; evaluations, distinct layouts and FEMM solves are all counted.

Usage:  python thesis_synrm_opt.py --out <run folder> [--jobs ga50,ql,ga25] [--smoke]
Resume: run the same command again: finished jobs are skipped, solved layouts come from the cache and
        the seeded search replays to where it stopped.
"""
import argparse, hashlib, json, os, platform, random, signal, sys, time
from datetime import datetime, timezone
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import thesis_synrm_femm as TS                       # noqa: E402  (FEMM model, gate-checked)
femm = TS.femm

IDX7 = list(range(0, len(TS.TIMES), 4))              # MagNet instants 0, 4, ..., 24
IDX28 = list(range(len(TS.TIMES)))
ROT_SIGN = +1                                        # chosen in the gate run from the MagNet match


def now():
    return datetime.now(timezone.utc)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


class Log:
    def __init__(self, path):
        self.f = open(path, 'a')

    def __call__(self, msg):
        line = f'{now().strftime("%m-%d %H:%M:%S")} {msg}'
        print(line, flush=True)
        self.f.write(line + '\n')
        self.f.flush()


# ---------------------------------------------------------------- memory watch (no extra packages)
def _rss_mb(pid):
    try:
        for line in open(f'/proc/{pid}/status'):
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def femm_rss_mb():
    """RSS of the FEMM processes started by this run (descendants of this process)."""
    me = os.getpid()
    parent = {}
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                parent[int(d)] = int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                pass
    kids, frontier = set(), {me}
    while frontier:
        frontier = {p for p, pp in parent.items() if pp in frontier and p not in kids}
        kids |= frontier
    if not kids:                                     # FEMM not started as a child: match by name
        for p in parent:
            try:
                if any(n in open(f'/proc/{p}/comm').read().lower() for n in ('femm', 'fkn')):
                    kids.add(p)
            except OSError:
                pass
    return sum(_rss_mb(p) for p in kids)


# ---------------------------------------------------------------- FEMM evaluator with a layout cache
class Evaluator:
    def __init__(self, out, log, restart_every=150, rss_limit_mb=3000, cache_path=None):
        self.out, self.log = out, log
        self.cache_path = cache_path or os.path.join(out, 'cache_designs.jsonl')
        self.cache, self.offset = {}, 0
        self._refresh()
        self.base = os.path.abspath(os.path.join(out, 'base_grid.fem'))
        self.tmp = os.path.abspath(os.path.join(out, '_tmp_solve.fem'))
        self.cells = [l for l in TS.SPEC['femm_regions']['grid']['labels'] if l['role'][0] == 'cell']
        self.restart_every, self.rss_limit = restart_every, rss_limit_mb
        self.is_open, self.n_open, self.n_solved, self.n_calls, self.info = False, 0, 0, 0, None
        log(f'cache: {len(self.cache)} solved layouts loaded from {self.cache_path}')

    def _refresh(self):
        """Read complete lines added to the cache file since the last read (the file can be shared by
        several runs at once; a line still being written is left for the next read)."""
        if not os.path.exists(self.cache_path):
            return
        with open(self.cache_path, 'rb') as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b'\n') + 1
        for line in data[:end].splitlines():
            try:
                r = json.loads(line)
                self.cache[r['key']] = r
            except (ValueError, KeyError):            # blank or cut-off line after a stop
                pass
        self.offset += end

    @staticmethod
    def key(g6):
        return ''.join(str(int(v)) for v in np.asarray(g6, int).ravel())

    def _open(self):
        femm.openfemm(1)
        self.info = TS.build('thesis_opt', self.base, self.log)   # thesis M-19 case; cells reset below
        self.is_open, self.n_open = True, 0
        self.log(f'FEMM opened; base model built (steel {self.info["steel"]}, '
                 f'custom B-H {self.info["custom_BH"]}, rotor edge {self.info["rotor_edge"]})')

    def close(self):
        if self.is_open:
            try:
                femm.closefemm()
            except Exception as exc:
                self.log(f'closefemm error {exc!r}')
            self.is_open = False
            time.sleep(5)                                    # FEMM 5 needs the old instance gone

    def _set_layout(self, F):
        steel = self.info['steel']
        for lab in self.cells:
            r, c = lab['role'][1], lab['role'][2]
            femm.mi_selectlabel(lab['x'], lab['y'])
            femm.mi_setblockprop(steel if F[r, c] == 1 else 'Air', 1, 0, '<None>', 0, TS.G_ROTOR, 0)
            femm.mi_clearselected()

    def _solve(self, F, idx, keep=None):
        self._set_layout(F)
        rows = []
        for k in idx:
            t = TS.TIMES[k]
            theta = ROT_SIGN * TS.DEG_PER_S * t
            cur = TS.phase_currents(t)
            for ph in 'ABC':
                femm.mi_modifycircprop(ph, 1, cur[ph])
            femm.mi_modifyboundprop(TS.GAP, 10, theta)
            femm.mi_saveas(self.tmp.replace('\\', '/'))
            femm.mi_analyse(0)
            femm.mi_loadsolution()
            if keep and k == 0:
                import shutil
                shutil.copyfile(self.tmp[:-4] + '.ans', keep + '_t0.ans')
            tq = femm.mo_gapintegral(TS.GAP, 0)
            tq = float(tq[0] if isinstance(tq, (list, tuple)) else tq)
            femm.mo_close()
            rows.append([k, round(theta, 4), tq])
        if keep:                                             # case file at rotor 0, currents of t = 0
            cur = TS.phase_currents(0.0)
            for ph in 'ABC':
                femm.mi_modifycircprop(ph, 1, cur[ph])
            femm.mi_modifyboundprop(TS.GAP, 10, 0.0)
            femm.mi_saveas((keep + '.fem').replace('\\', '/'))
        return rows

    def _run(self, F, idx, keep=None):
        for attempt in (1, 2):
            try:
                if not self.is_open or self.n_open >= self.restart_every:
                    self.close()
                    self._open()
                t0 = time.time()
                rows = self._solve(F, idx, keep)
                self.n_open += 1
                return rows, time.time() - t0
            except Exception as exc:
                self.log(f'FEMM error (attempt {attempt}): {exc!r}; restarting FEMM')
                self.close()
                self.is_open = False
                time.sleep(10)
                if attempt == 2:
                    raise

    def torque(self, g6):
        """Mean torque (N m, 7 instants) of a 6 x 6 worm-frame grid (1 iron, 0 air)."""
        self.n_calls += 1
        k = self.key(g6)
        if k in self.cache:
            return self.cache[k]['T7']
        self._refresh()                                    # another run may have solved it
        if k in self.cache:
            self.n_shared = getattr(self, 'n_shared', 0) + 1
            return self.cache[k]['T7']
        g6 = np.asarray(g6, int)
        rows, dt = self._run(TS.full_grid(g6), IDX7)
        self.n_solved += 1
        rec = {'key': k, 'T7': float(np.mean([r[2] for r in rows])), 'steps': rows,
               'air': int((g6 == 0).sum()), 'solve_s': round(dt, 1),
               'femm_rss_mb': round(femm_rss_mb(), 1), 'py_rss_mb': round(_rss_mb(os.getpid()), 1),
               'utc': now().isoformat(timespec='seconds'), 'n_solved_session': self.n_solved}
        with open(self.cache_path, 'ab') as f:              # one write per line (shared file)
            f.write((json.dumps(rec) + '\n').encode())
        self.cache[k] = rec
        self.log(f'  solve {self.n_solved:4d}  {k}  air {rec["air"]:2d}  T7 {rec["T7"]:8.4f} N m  '
                 f'{dt:5.1f} s  FEMM {rec["femm_rss_mb"]:.0f} MB  py {rec["py_rss_mb"]:.0f} MB')
        if rec['femm_rss_mb'] > self.rss_limit:
            self.log(f'FEMM above {self.rss_limit} MB: restart before the next solve')
            self.n_open = self.restart_every
        return rec['T7']

    def full28(self, g6, keep):
        rows, dt = self._run(TS.full_grid(np.asarray(g6, int)), IDX28, keep)
        T = np.array([r[2] for r in rows])
        return {'key': self.key(g6), 'mean_28': float(T.mean()), 'mean_every_4th': float(T[::4].mean()),
                'min': float(T.min()), 'max': float(T.max()),
                'ripple_pct': float((T.max() - T.min()) / abs(T.mean()) * 100) if T.mean() else None,
                'steps': rows, 'solve_s': round(dt, 1), 'files': [os.path.basename(keep) + '.fem',
                                                                   os.path.basename(keep) + '_t0.ans']}


def show(g6):
    return '\n'.join(''.join('#' if v else '.' for v in row) for row in np.asarray(g6, int))


# ---------------------------------------------------------------- GA environment (steps_worm.m)
GA_MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, 1), 3: (0, -1)}     # up, down, right, left


def ga_layout(moves):
    """steps_worm.m + worm_move.m: 3 wall, 1 iron, 2 free lane, 5 worm, 0 air.  Returns the 6 x 6 grid."""
    S = np.full((8, 9), 3, int)
    S[1:7, 1:7] = 1
    S[1:7, 7] = 2                                    # state(2:7, end-1) = 2: lane beside the grid

    def move(r, c):
        S[S == 5] = 0
        if S[r, c] == 3:
            return True
        S[r, c] = 5
        return False

    r, c = 1, 4                                      # posR = 2, posC = 5 (MATLAB, 1-based)
    move(r, c)
    for a in moves:
        dr, dc = GA_MOVES[int(a)]
        if not move(r + dr, c + dc):
            r, c = r + dr, c + dc
        S[1:7, 1] = 1                                # state(2:7, 2) = 1: this column stays iron
        S[1:7, 7] = 2
        S[r, c] = 5
    S[S == 5] = 0
    return S[1:7, 1:7].copy()


def ga_objective(g6, ev):
    """Cal_Obj_fn.m: -T_avg inside 10 <= air cells <= 18, else the penalty y1 + y2 (minimised)."""
    air = int((np.rot90(g6, 3) == 0).sum())
    y1, y2 = max(air - 18, 0), abs(min(air - 10, 0))
    if y1 == 0 and y2 == 0:
        return -ev.torque(g6), air, True
    return float(y1 + y2), air, False


def run_ga(ev, log, out, m=25, pop_size=50, n_gen=100, stall_limit=25, cxpb=0.8, mutpb=0.2,
           hof_size=5, seed=42):
    from deap import base, creator, tools
    random.seed(seed)
    np.random.seed(seed)
    if not hasattr(creator, 'FitMinSyn'):
        creator.create('FitMinSyn', base.Fitness, weights=(-1.0,))
        creator.create('IndSyn', list, fitness=creator.FitMinSyn)
    tb = base.Toolbox()
    tb.register('attr', random.randint, 0, 3)
    tb.register('individual', tools.initRepeat, creator.IndSyn, tb.attr, n=m)
    tb.register('population', tools.initRepeat, list, tb.individual)
    tb.register('mate', tools.cxTwoPoint)
    tb.register('mutate', tools.mutUniformInt, low=0, up=3, indpb=max(0.02, 1.0 / m))
    tb.register('select', tools.selTournament, tournsize=3)
    hof = tools.HallOfFame(hof_size)
    hist = open(os.path.join(out, 'evaluations.jsonl'), 'w')
    seen, solved0, calls0, t_start = set(), ev.n_solved, ev.n_calls, time.time()
    gens = []
    n_eval = [0]

    def evaluate(ind, gen):
        g6 = ga_layout(ind)
        f, air, feas = ga_objective(g6, ev)
        n_eval[0] += 1
        if feas:
            seen.add(ev.key(g6))
        hist.write(json.dumps({'gen': gen, 'eval': n_eval[0], 'moves': ''.join(map(str, ind)),
                               'key': ev.key(g6), 'air': air, 'feasible': feas, 'f': f}) + '\n')
        hist.flush()
        return (f,)

    def record(gen, nevals, pop):
        fs = np.array([i.fitness.values[0] for i in pop])
        feas = fs[fs < 0]
        b = hof[0]
        row = {'gen': gen, 'nevals': nevals, 'evals_total': n_eval[0], 'best_f': b.fitness.values[0],
               'best_T': -b.fitness.values[0] if b.fitness.values[0] < 0 else None,
               'pop_mean_T_feasible': float(-feas.mean()) if feas.size else None,
               'pop_feasible': int(feas.size), 'distinct_layouts': len(seen),
               'femm_designs_solved': ev.n_solved - solved0, 'elapsed_s': round(time.time() - t_start, 1)}
        gens.append(row)
        json.dump(gens, open(os.path.join(out, 'ga_log.json'), 'w'), indent=1)
        log(f'GA gen {gen:3d}: evals {n_eval[0]:5d}  best T {row["best_T"]}  feasible {row["pop_feasible"]}'
            f'/{len(pop)}  layouts {len(seen)}  FEMM designs {row["femm_designs_solved"]}')

    pop = tb.population(n=pop_size)
    for ind in pop:
        ind.fitness.values = evaluate(ind, 0)
    hof.update(pop)
    record(0, len(pop), pop)
    best, stall, best_gen, best_eval = hof[0].fitness.values[0], 0, 0, n_eval[0]
    for gen in range(1, n_gen + 1):
        off = list(map(tb.clone, tb.select(pop, len(pop) - hof_size)))
        for c1, c2 in zip(off[::2], off[1::2]):
            if random.random() < cxpb:
                tb.mate(c1, c2)
                del c1.fitness.values
                del c2.fitness.values
        for mu in off:
            if random.random() < mutpb:
                tb.mutate(mu)
                del mu.fitness.values
        off.extend(tb.clone(i) for i in hof)
        invalid = [i for i in off if not i.fitness.valid]
        for i in invalid:
            i.fitness.values = evaluate(i, gen)
        pop[:] = off
        hof.update(pop)
        record(gen, len(invalid), pop)
        if hof[0].fitness.values[0] < best - 1e-6:
            best, stall, best_gen, best_eval = hof[0].fitness.values[0], 0, gen, n_eval[0]
        else:
            stall += 1
        if stall >= stall_limit:
            log(f'GA stall limit: {stall_limit} generations without improvement, stop at generation {gen}')
            break
    hist.close()
    g6 = ga_layout(hof[0])
    res = {'algorithm': 'GA (SeqTO-v1, steps_worm.m)', 'seed': seed,
           'settings': {'m': m, 'pop': pop_size, 'max_gen': n_gen, 'stall': stall_limit, 'cxpb': cxpb,
                        'mutpb': mutpb, 'indpb': max(0.02, 1.0 / m), 'tournament': 3, 'elites': hof_size,
                        'air_cells': [10, 18]},
           'generations_run': gens[-1]['gen'], 'evaluations': n_eval[0], 'distinct_layouts': len(seen),
           'femm_designs_solved': ev.n_solved - solved0, 'femm_calls': ev.n_calls - calls0,
           'best': {'moves': ''.join(map(str, hof[0])), 'grid6': g6.tolist(), 'key': ev.key(g6),
                    'T7': -hof[0].fitness.values[0], 'air': int((g6 == 0).sum()),
                    'found_gen': best_gen, 'found_after_evals': best_eval},
           'hall_of_fame': [{'moves': ''.join(map(str, i)), 'f': i.fitness.values[0],
                             'key': ev.key(ga_layout(i))} for i in hof],
           'elapsed_s': round(time.time() - t_start, 1)}
    log(f'GA done: best T7 {res["best"]["T7"]:.4f} N m, generation {best_gen}, {n_eval[0]} evaluations, '
        f'{len(seen)} layouts\n{show(g6)}')
    return res


# ---------------------------------------------------------------- QL environment (env_Worm_SRM_5X5.py)
class WormEnvTD:
    """IGTE_worm_TD env: padded 8 x 8 grid, 3 wall, 1 iron, 5 air, 0 worm.  MagNet -> FEMM."""
    ACT = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0)}        # right, left, up, down

    def __init__(self, ev, max_steps=15, max_iron=15, penalty=-3):
        self.ev, self.max_steps, self.max_iron, self.penalty = ev, max_steps, max_iron, penalty
        self.frame_idx, self.fe_calls = -1, 0

    def _grid(self, padded):
        s = padded[1:7, 1:7].copy()
        s[s == 5] = 0
        return s.astype(int)

    def reset(self):
        self.netT, self.step_count, self.issue, self.done = 0.0, 0, 0, 0
        self.posR, self.posC = 1, 4
        self.frame_idx += 1
        ob = np.ones((6, 6))
        ob[self.posR - 1, self.posC - 1] = 0
        T = self.ev.torque(ob)
        self.fe_calls += 1
        ob = np.full((8, 8), 3.0)
        ob[1:7, 1:7] = 1
        ob[self.posR, self.posC] = 0
        self.past_states, self.past_rewards, self.actions = [ob.copy()], [T * 100], []
        return ob[1:7, 1:7].flatten().copy()

    def _clean_up(self, m):
        m[m == 0] = 5
        m[0, :] = 3
        m[-1, :] = 3
        m[:, 0] = 3
        m[:, -1] = 3
        m[self.posR, self.posC] = 0
        return m

    def _move(self, m):
        m[m == 0] = 5
        m[self.posR, self.posC] = 0
        return m

    def step(self, action):
        state = self.past_states[-1].copy()
        self.step_count += 1
        self.R, self.count = 0.0, 0
        self.actions.append(int(action))
        dr, dc = self.ACT[int(action)]
        self.posR += dr
        self.posC += dc
        v = state[self.posR, self.posC]
        if v == 1:
            state2, self.issue = self._move(state), 0
        elif v == 5:
            state2, self.issue = self._move(state), 1
        else:
            self.posR -= dr
            self.posC -= dc
            self.issue = 2
        if self.issue == 0:
            new_state = self._clean_up(state2)
            T = self.ev.torque(self._grid(state2))
            self.fe_calls += 1
            self.netT = T
            F = T * 100
            self.R = F - self.past_rewards[-1]
            self.past_rewards.append(F)
        elif self.issue == 1:
            new_state = self._clean_up(state2)
            self.R = self.penalty + 1
        else:
            new_state = self._clean_up(state)
            self.R = self.penalty
        n5 = int((new_state == 5).sum())
        self.count = n5 + 1 if n5 else 0
        if self.count > self.max_iron or self.step_count == self.max_steps:
            self.done = 1.0
        if new_state[self.posR, self.posC] != 0:
            raise RuntimeError('worm outside the geometry')
        self.past_states.append(new_state.copy())
        return new_state[1:7, 1:7].flatten().copy(), self.R, self.done, {}

    def grid(self):
        return self._grid(self.past_states[-1])


def _normalize(q):
    if np.unique(q).size == 1:
        return np.ones(4) * .25
    a = (q - q.min()) / (q.max() - q.min())
    return a / a.sum()


def run_ql(ev, log, out, episodes=100, lr=0.8, gamma=0.95, max_eps=1.0, min_eps=0.1, decay=0.05,
           play_time=5, max_steps=15, seed=0, explore='qweighted', update='avg', max_hours=None):
    """Thesis settings are the defaults.  Variants (Saman 2026-12-10 10:37 UTC, 'run few simultaneous
    experiments on q learning with few modifications'): explore='uniform' draws the exploratory action
    uniformly instead of from the min-max normalised Q-values (which never pick the lowest-valued
    action); update='standard' is the textbook Q update Q += lr (r + gamma max Q' - Q) instead of the
    thesis's visit-count average; update='mc' backs the full return of the episode up to every step taken
    (Monte Carlo control, Q += lr (G - Q)) and update='mcmax' keeps the best return seen after each step
    (Q = max(Q, G); both added 2026-12-10 18:2x UTC after the one-step runs kept the straight cut); decay, gamma, episodes, max_steps and seed as named; max_hours stops
    after the episode in which the wall-clock limit passes (a last greedy play is then added)."""
    random.seed(seed)
    np.random.seed(seed)
    env = WormEnvTD(ev, max_steps=max_steps)
    Q, N = {}, {}
    seen, solved0, calls0, t_start = set(), ev.n_solved, ev.n_calls, time.time()

    def k(s):
        return ''.join(str(int(v)) for v in s)

    def ensure(s):
        if s not in Q:
            Q[s], N[s] = np.zeros(4), np.zeros(4)

    def note(g):
        seen.add(ev.key(g))

    ep_f = open(os.path.join(out, 'episodes.jsonl'), 'w')
    play_f = open(os.path.join(out, 'plays.jsonl'), 'w')
    best, last_play = {'T7': -np.inf}, None
    eps = max_eps
    state = env.reset()                              # QL_SRM_5X5.py resets once before the loop
    note(env.grid())
    ensure(k(state))
    played_after, ep_done = None, -1
    for ep in range(episodes):
        if max_hours and time.time() - t_start > max_hours * 3600:
            log(f'QL wall-clock limit {max_hours} h reached before episode {ep}: stop')
            break
        ep_done = ep
        env.frame_idx = ep                           # `for env.frame_idx in range(...)`
        state = env.reset()
        note(env.grid())
        total, expl, netT, eps_used, traj = 0.0, 0, 0.0, eps, []
        for _ in range(max_steps):
            s = k(state)
            ensure(s)
            if random.uniform(0, 1) > eps:
                a = int(np.argmax(Q[s]))
            else:
                p = _normalize(Q[s]) if explore == 'qweighted' else np.ones(4) / 4
                a = int(np.random.choice(np.arange(0, 4), p=p))
                expl += 1
            new_state, r, done, _ = env.step(a)
            note(env.grid())
            s2 = k(new_state)
            ensure(s2)
            if update == 'avg':                      # thesis: visit-count-averaged update
                Q[s][a] = Q[s][a] * N[s][a] + lr * (r + gamma * np.max(Q[s2]) - Q[s][a])
                N[s][a] += 1
                Q[s][a] = Q[s][a] / N[s][a]
            elif update == 'standard':               # textbook one-step Q-learning
                Q[s][a] = Q[s][a] + lr * (r + gamma * np.max(Q[s2]) - Q[s][a])
                N[s][a] += 1
            else:                                    # 'mc' / 'mcmax': full-return backup at the episode end
                traj.append((s, a, r))
            total += r
            state = new_state
            if done:
                netT = env.netT
                break
        if update in ('mc', 'mcmax'):                # Monte Carlo control: each (s, a) gets the return that followed it
            G = 0.0
            for s_, a_, r_ in reversed(traj):
                G = r_ + gamma * G
                N[s_][a_] += 1
                Q[s_][a_] = max(Q[s_][a_], G) if update == 'mcmax' else Q[s_][a_] + lr * (G - Q[s_][a_])
        eps = min_eps + (max_eps - min_eps) * np.exp(-decay * env.frame_idx)
        g = env.grid()
        Tf = ev.torque(g)                            # final layout (always solved already: cache)
        row = {'episode': ep, 'epsilon': round(float(eps_used), 4), 'reward': round(total, 4),
               'air_count': env.count, 'explore': expl, 'steps': env.step_count, 'netT': netT,
               'final_key': ev.key(g), 'final_T7': Tf, 'actions': ''.join(map(str, env.actions)),
               'fe_calls': env.fe_calls, 'distinct_layouts': len(seen),
               'femm_designs_solved': ev.n_solved - solved0, 'elapsed_s': round(time.time() - t_start, 1)}
        ep_f.write(json.dumps(row) + '\n')
        ep_f.flush()
        log(f'QL ep {ep:3d}: eps {eps_used:.3f} reward {total:8.2f} air {env.count:2d} explore {expl:2d} '
            f'final T7 {Tf:.4f}  layouts {len(seen)}  FEMM designs {row["femm_designs_solved"]}')
        if env.frame_idx % play_time == 0 or ep == episodes - 1:
            played_after = ep
            state = env.reset()
            note(env.grid())
            done, ep_r, netT_p = False, 0.0, 0.0
            while not done:
                s = k(state)
                ensure(s)
                state, r, done, _ = env.step(int(np.argmax(Q[s])))
                note(env.grid())
                ep_r += r
                if done:
                    netT_p = env.netT
            g = env.grid()
            prow = {'after_episode': ep, 'reward': round(ep_r, 4), 'air_count': env.count, 'netT': netT_p,
                    'final_key': ev.key(g), 'final_T7': ev.torque(g), 'actions': ''.join(map(str, env.actions)),
                    'fe_calls': env.fe_calls}
            play_f.write(json.dumps(prow) + '\n')
            play_f.flush()
            log(f'QL greedy play after ep {ep}: reward {ep_r:8.2f} air {env.count} T7 {prow["final_T7"]:.4f}')
            last_play = prow
    if ep_done >= 0 and played_after != ep_done:     # stopped early: one greedy play of the final table
        state = env.reset()
        note(env.grid())
        done, ep_r = False, 0.0
        while not done:
            s = k(state)
            ensure(s)
            state, r, done, _ = env.step(int(np.argmax(Q[s])))
            note(env.grid())
            ep_r += r
        g = env.grid()
        last_play = {'after_episode': ep_done, 'reward': round(ep_r, 4), 'air_count': env.count,
                     'final_key': ev.key(g), 'final_T7': ev.torque(g), 'actions': ''.join(map(str, env.actions)),
                     'fe_calls': env.fe_calls, 'extra_final_play': True}
        play_f.write(json.dumps(last_play) + '\n')
        log(f'QL final greedy play after ep {ep_done}: reward {ep_r:8.2f} T7 {last_play["final_T7"]:.4f}')
    ep_f.close()
    play_f.close()
    for key_ in seen:
        T = ev.cache[key_]['T7']
        if T > best['T7']:
            best = {'key': key_, 'T7': T}
    gbest = np.array([int(c) for c in best['key']]).reshape(6, 6)
    json.dump({s: {'q': Q[s].tolist(), 'n': N[s].tolist()} for s in Q},
              open(os.path.join(out, 'q_table.json'), 'w'))
    res = {'algorithm': 'tabular Q-learning (SeqTO-v1, IGTE_worm_TD)', 'seed': seed,
           'settings': {'episodes': episodes, 'lr': lr, 'gamma': gamma, 'epsilon': [max_eps, min_eps],
                        'decay': decay, 'play_every': play_time, 'max_steps': max_steps, 'max_air': 15,
                        'explore': explore, 'update': update, 'max_hours': max_hours,
                        'reward': '100 x torque gain; -3 wall; -2 air revisit'},
           'episodes_done': ep_done + 1, 'shared_cache_hits': getattr(ev, 'n_shared', 0),
           'fe_calls_thesis_style': env.fe_calls, 'distinct_layouts': len(seen),
           'femm_designs_solved': ev.n_solved - solved0, 'femm_calls': ev.n_calls - calls0,
           'q_states': len(Q), 'best_seen': {**best, 'grid6': gbest.tolist(), 'air': int((gbest == 0).sum())},
           'final_greedy_play': last_play, 'elapsed_s': round(time.time() - t_start, 1)}
    log(f'QL done: best layout seen T7 {best["T7"]:.4f} N m; last greedy play T7 '
        f'{last_play["final_T7"] if last_play else None}\n{show(gbest)}')
    return res


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', default='ga50,ql,ga25')
    ap.add_argument('--smoke', action='store_true', help='tiny GA and QL runs to check the machinery')
    ap.add_argument('--restart-every', type=int, default=150)
    ap.add_argument('--stall', type=int, default=25, help='GA stall generations (thesis table 25)')
    ap.add_argument('--cache', default=None, help='layout cache file, may be shared by parallel runs')
    ap.add_argument('--seed', type=int, default=None, help='QL seed (default 0) / GA seed (default 42)')
    ap.add_argument('--ql-episodes', type=int, default=100)
    ap.add_argument('--ql-decay', type=float, default=0.05)
    ap.add_argument('--ql-gamma', type=float, default=0.95)
    ap.add_argument('--ql-steps', type=int, default=15)
    ap.add_argument('--ql-explore', default='qweighted', choices=['qweighted', 'uniform'])
    ap.add_argument('--ql-update', default='avg', choices=['avg', 'standard', 'mc', 'mcmax'])
    ap.add_argument('--max-hours', type=float, default=None, help='QL wall-clock limit')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = Log(os.path.join(a.out, 'log.txt'))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    info_path = os.path.join(a.out, 'run_info.json')
    info = json.load(open(info_path)) if os.path.exists(info_path) else {'starts': []}
    import deap
    info.update({'script_sha256': sha(os.path.abspath(__file__)),
                 'femm_model_sha256': sha(os.path.join(HERE, 'thesis_synrm_femm.py')),
                 'spec_sha256': sha(os.path.join(HERE, 'thesis_synrm_spec.json')),
                 'python': platform.python_version(), 'numpy': np.__version__, 'deap': deap.__version__,
                 'score': 'mean torque at MagNet instants ' + str(IDX7) + ' (rotor sign +1)',
                 'jobs': a.jobs, 'smoke': a.smoke, 'ga_stall': a.stall, 'restart_every': a.restart_every,
                 'argv': sys.argv[1:]})
    info['starts'].append(now().isoformat(timespec='seconds'))
    json.dump(info, open(info_path, 'w'), indent=1)
    log(f'start: jobs {a.jobs}{" (smoke)" if a.smoke else ""}; script {info["script_sha256"][:8]}')
    ev = Evaluator(a.out, log, restart_every=a.restart_every,
                   cache_path=os.path.abspath(a.cache) if a.cache else None)
    try:
        for job in a.jobs.split(','):
            jd = os.path.join(a.out, job)
            os.makedirs(jd, exist_ok=True)
            rp = os.path.join(jd, 'results.json')
            if os.path.exists(rp) and json.load(open(rp)).get('finished_utc'):
                log(f'job {job}: already finished, skipped')
                continue
            log(f'job {job}: start')
            t0 = now().isoformat(timespec='seconds')
            if job.startswith('ga'):
                pop = int(job[2:])
                kw = dict(m=25, pop_size=pop, n_gen=100, stall_limit=a.stall)
                if a.smoke:
                    kw = dict(m=25, pop_size=4, n_gen=1, stall_limit=1, hof_size=2)
                if a.seed is not None:
                    kw['seed'] = a.seed
                res = run_ga(ev, log, jd, **kw)
                picks = {'ga_best': res['best']['grid6']}
            elif job == 'ql':
                kw = dict(episodes=a.ql_episodes, decay=a.ql_decay, gamma=a.ql_gamma, max_steps=a.ql_steps,
                          explore=a.ql_explore, update=a.ql_update, max_hours=a.max_hours,
                          seed=0 if a.seed is None else a.seed)
                if a.smoke:
                    kw.update(episodes=2, play_time=1, max_steps=3)
                res = run_ql(ev, log, jd, **kw)
                picks = {'ql_best_seen': res['best_seen']['grid6']}
                if res['final_greedy_play']:
                    picks['ql_last_greedy'] = np.array([int(c) for c in res['final_greedy_play']['final_key']]
                                                       ).reshape(6, 6).tolist()
            else:
                raise SystemExit(f'unknown job {job}')
            res['check_28'] = {}
            done_keys = {}
            for name, g in picks.items():
                kk = Evaluator.key(g)
                if kk in done_keys:
                    res['check_28'][name] = {'same_as': done_keys[kk]}
                    continue
                log(f'job {job}: {name} at all 28 instants')
                res['check_28'][name] = ev.full28(g, os.path.join(jd, name))
                done_keys[kk] = name
                log(f'job {job}: {name} mean of 28 = {res["check_28"][name]["mean_28"]:.4f} N m')
            res.update({'started_utc': t0, 'finished_utc': now().isoformat(timespec='seconds')})
            json.dump(res, open(rp, 'w'), indent=1)
            with open(os.path.join(jd, 'MANIFEST.sha256'), 'w') as m:
                for f in sorted(os.listdir(jd)):
                    if f != 'MANIFEST.sha256':
                        m.write(f'{sha(os.path.join(jd, f))}  {f}\n')
            log(f'job {job}: finished')
    finally:
        ev.close()
        for f in os.listdir(a.out):
            if f.startswith('_tmp_'):
                os.remove(os.path.join(a.out, f))
    with open(os.path.join(a.out, 'MANIFEST.sha256'), 'w') as m:
        for f in sorted(os.listdir(a.out)):
            p = os.path.join(a.out, f)
            if os.path.isfile(p) and f != 'MANIFEST.sha256':
                m.write(f'{sha(p)}  {f}\n')
    log('all jobs done')


if __name__ == '__main__':
    main()
