"""c4_synrm_record.py -- file a finished SynRM GA run of thesis_synrm_opt.py as a compem_runs record.

Saman, 2026-12-30 15:13/15:15 UTC: "run additional SynRM GA seeds before closing R38 ... three seeds per configuration:
population 50 / stall 10, population 25 / stall 10, population 25 / stall 25 ... Report for every run: best average
torque, torque ripple, generation at which the best design was discovered, total evaluations, unique FEMM solves,
computational time, final rotor topology. Re-evaluate all final candidate rotors over the same 28 angular positions."
The runner itself is unchanged (C4/thesis_redo/thesis_synrm_opt.py, sha256 a86e47bb..., the version that made the
2026-12-10 runs); this script only reads its outputs and writes the record under runs/C4/<--section>/.
usage: python C4/thesis_redo/c4_synrm_record.py --run <out folder> --job ga50 --pop 50 --stall 10 --seed 1
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BOOK = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, BOOK)

APPROVAL = ("Saman, 2026-12-30 15:13 UTC (project chat): 'My recommendation is to run additional SynRM GA seeds before closing "
            "R38 ... I would request three seeds per configuration - Population 50, stall 10 - Population 25, stall 10 - "
            "Population 25, stall 25'; 15:15 UTC: 'Reuse the existing runs wherever compatible. Use matching seeds across "
            "configurations. Keep all other settings unchanged ... Re-evaluate all final candidate rotors over the same 28 "
            "angular positions ... You have my approval to proceed with all the above experiments without waiting for further "
            "confirmation.'")
EARLIER_STUDY = {'GA_SynRM_torque_Nm': 3.40, 'GA_SynRM_FE_evaluations': 3000, 'laptop_runs_2026-12-10':
                 {'record': 'runs/C4/4.5/2026-12-11_053335_synrm_femm_ga', 'ga50_stall10_seed42_T28': 3.3958,
                  'ga25_stall10_seed42_T28': 2.410}}


def show(g6):
    return '\n'.join(''.join('#' if v else '.' for v in row) for row in g6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='the --out folder of thesis_synrm_opt.py')
    ap.add_argument('--job', required=True, help='ga50 or ga25')
    ap.add_argument('--pop', type=int, required=True)
    ap.add_argument('--stall', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--section', default='4.5')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--env-note', default='Hugging Face Jobs cpu-upgrade machine, Ubuntu 24.04, the laptop\'s FEMM 5 (femm-qt) build, '
                                          'one run per machine (C5/thesis_redo/cloud/run_synrm_ga.sh)')
    a = ap.parse_args()
    import compem_runs as cr
    run_dir = os.path.abspath(a.run)
    jd = os.path.join(run_dir, a.job)
    res = json.load(open(os.path.join(jd, 'results.json')))
    info = json.load(open(os.path.join(run_dir, 'run_info.json')))
    assert res['settings']['pop'] == a.pop and res['settings']['stall'] == a.stall and res['seed'] == a.seed, (res['settings'], res['seed'])
    tag = a.tag or f'synrm_femm_ga_p{a.pop}_s{a.stall}_seed{a.seed}'
    c28 = res['check_28']['ga_best']
    run = cr.start(a.section, tag, seed=a.seed, config={
        'approval': APPROVAL, 'experiment': 'SynRM GA repeatability and stopping criterion (box C4-R38)',
        'command': 'cd ' + BOOK + ' && ' + ' '.join(info.get('argv', [])), 'runner': 'C4/thesis_redo/thesis_synrm_opt.py',
        'runner_sha256': info.get('script_sha256'), 'femm_model_sha256': info.get('femm_model_sha256'),
        'spec_sha256': info.get('spec_sha256'), 'settings': res['settings'], 'score': info.get('score'),
        'algorithm': res['algorithm'], 'python': info.get('python'), 'numpy': info.get('numpy'), 'deap': info.get('deap'),
        'env': a.env_note, 'restart_every': info.get('restart_every')})
    for name, desc in (('thesis_synrm_opt.py', 'experiment code: the GA / QL runner (unchanged since 2026-12-10)'),
                       ('thesis_synrm_femm.py', 'experiment code: FEMM model of the thesis SynRM (gate-checked)'),
                       ('thesis_synrm_spec.json', 'geometry, winding, materials and MagNet references read out of the thesis files')):
        run.input(os.path.join(HERE, name), desc)
    for name in sorted(os.listdir(jd)):
        p = os.path.join(jd, name)
        if os.path.isfile(p):
            run.add_file(p)
    for name in ('log.txt', 'run_info.json', 'cache_designs.jsonl', 'MANIFEST.sha256'):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            run.add_file(p, name if name != 'MANIFEST.sha256' else 'MANIFEST_run.sha256')
    label = f'SynRM GA pop {a.pop} stall {a.stall} seed {a.seed}'
    b = res['best']
    m = {f'{label} | best T7 [N m]': b['T7'], f'{label} | best mean of 28 [N m]': c28['mean_28'],
         f'{label} | best ripple [%]': c28['ripple_pct'], f'{label} | best min [N m]': c28['min'],
         f'{label} | best max [N m]': c28['max'], f'{label} | best air cells': b['air'],
         f'{label} | found at generation': b['found_gen'], f'{label} | found after evaluations': b['found_after_evals'],
         f'{label} | generations run': res['generations_run'], f'{label} | evaluations': res['evaluations'],
         f'{label} | distinct layouts': res['distinct_layouts'], f'{label} | unique FEMM solves (layouts solved)': res['femm_designs_solved'],
         f'{label} | FEMM calls (cached or not)': res['femm_calls'], f'{label} | FEMM solves incl. 28-instant check': res['femm_designs_solved'] * 7 + 28,
         f'{label} | wall time [s]': res['elapsed_s'], f'{label} | population': a.pop, f'{label} | stall generations': a.stall,
         f'{label} | earlier study GA torque [N m]': EARLIER_STUDY['GA_SynRM_torque_Nm'],
         f'{label} | earlier study GA FE evaluations': EARLIER_STUDY['GA_SynRM_FE_evaluations'],
         f'{label} | laptop run 2026-12-10 pop 50 stall 10 seed 42 mean of 28 [N m]': EARLIER_STUDY['laptop_runs_2026-12-10']['ga50_stall10_seed42_T28'],
         f'{label} | laptop run 2026-12-10 pop 25 stall 10 seed 42 mean of 28 [N m]': EARLIER_STUDY['laptop_runs_2026-12-10']['ga25_stall10_seed42_T28']}
    run.metrics(m)
    run.note('T7', 'mean torque over MagNet instants 0, 4, ..., 24 (the GA score); mean of 28 = all 28 instants re-solved at the end')
    run.note('torque', 'N m, whole machine (mo_gapintegral on the air-gap element, x1 since the quarter model is anti-periodic), rotor sign +1')
    run.note('unique FEMM solves', 'distinct layouts solved (7 instants each); a repeated layout is read from the run\'s own cache')
    run.note('topology', 'best rotor 6x6 (1 iron, 0 air), MATLAB frame:\n' + show(b['grid6']) + '\nmoves ' + b['moves'])
    run.note('pin', 'not pinned by the run; the book text decides')
    run.finish()
    print(f'record filed: {run.path}')
    with open(os.path.join(run_dir, 'record_path.txt'), 'w') as f:
        f.write(str(run.path) + '\n')


if __name__ == '__main__':
    main()
