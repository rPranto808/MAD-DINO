"""Builds reference_results.json: every recorded MAD-DINO (dino_lora / W3-) result the notebook compares with, read from
the project's recorded files (nothing is typed by hand).

Sources (read only):
  W-E rule output      Thesis/analysis/w_e_2026-11-10/we_rules.json        table 'W3- / <dataset>' (per-seed dataset DSC)
  skin rule output     Thesis/analysis/w5_skin_2026-11-20/sk_rules_result.json   descriptive 'W3- / PH2', 'W3- / ISIC2018'
  fundus rule output   Thesis/analysis/w6_fundus_2026-11-21/fd_rules_result.json descriptive 'W3- / <set> / <task>'
  run summaries        released core package (Kvasir, BUSI) and the downloaded skin / fundus session outputs:
                       best epoch, best validation DSC and the recorded software environment of every run.
usage: python -I build_reference.py <out.json>
"""
import glob, json, os, sys, zipfile

TH = r'E:\Projects\WavDisNet\Thesis'
CORE_ZIP = r'D:\checkpoint_wavdisnet-w_e\wavdisnet_w3_core.zip'
SEEDS = [42, 1234, 2024, 3407, 777]          # order of per_seed in we_rules.json (checked against the per-seed differences)
WE = json.load(open(os.path.join(TH, 'analysis', 'w_e_2026-11-10', 'we_rules.json')))['primary']['table']
SK = json.load(open(os.path.join(TH, 'analysis', 'w5_skin_2026-11-20', 'sk_rules_result.json')))['descriptive']
FD = json.load(open(os.path.join(TH, 'analysis', 'w6_fundus_2026-11-21', 'fd_rules_result.json')))['descriptive']
REFUGE_VAL_OVERLAP = ['V0187', 'V0258', 'V0313', 'V0353']

ref = {}


def put(source, dataset, role, n_images, per_seed, evidence, convention='mean over all images', exclude=()):
    vals = [per_seed[s]['DSC'] for s in SEEDS]
    m = sum(vals) / 5
    sd = (sum((v - m) ** 2 for v in vals) / 4) ** 0.5
    ref.setdefault(source, {})[dataset] = dict(
        role=role, n_images=n_images, convention=convention, exclude_ids=list(exclude),
        per_seed={str(s): per_seed[s] for s in SEEDS}, mean_DSC=m, sd_DSC=sd, evidence=evidence)


# ---- Kvasir-SEG and BUSI sources (W-E rules; DSC only, dataset mean of per-image DSC, all images)
W_E = 'Thesis/analysis/w_e_2026-11-10/we_rules.json (table, W3- = MAD-DINO)'
for source, sets in (('Kvasir', [('Kvasir', 'seen (in-domain test)', 100), ('CVC-300', 'unseen', 60),
                                 ('CVC-ColonDB', 'unseen', 380), ('ETIS', 'unseen', 196),
                                 ('CVC-ClinicDB-dev', 'development', 612), ('PolypGen', 'locked', 1409)]),
                     ('BUSI', [('BUSI', 'seen (in-domain test)', 161), ('STU', 'unseen', 42), ('BUS-BRA', 'locked', 1874)])):
    for name, role, n in sets:
        key = 'CVC-ClinicDB-dev' if name == 'CVC-ClinicDB-dev' else name
        e = WE[f'W3- / {key}']
        assert len(e['per_seed']) == 5 and abs(sum(e['per_seed']) / 5 - e['mean']) < 1e-9
        put(source, name, role, n, {s: dict(DSC=v / 100) for s, v in zip(SEEDS, e['per_seed'])}, W_E)

# ---- ISIC 2018 source (skin rules, descriptive per seed: DSC, IoU)
SK_E = 'Thesis/analysis/w5_skin_2026-11-20/sk_rules_result.json (descriptive, W3-)'
for name, key, role, n in (('ISIC2018', 'ISIC2018', 'seen (in-domain test)', 261), ('PH2', 'PH2', 'unseen', 200)):
    recs = {r['seed']: r for r in SK[f'W3- / {key}']}
    put('ISIC2018', name, role, n, {s: dict(DSC=recs[s]['DSC'] / 100, IoU=recs[s]['IoU'] / 100) for s in SEEDS}, SK_E)

# ---- REFUGE sources (fundus rules, descriptive per seed; REFUGE validation without its 4 overlap images)
FD_E = 'Thesis/analysis/w6_fundus_2026-11-21/fd_rules_result.json (descriptive, W3-)'
for task in ('OD', 'OC'):
    for name, key, role, n, excl in ((f'REFUGE-{task}', 'REFUGE', 'seen (in-domain test)', 80, []),
                                     (f'REFUGEval-{task}', 'REFUGEval', 'unseen', 396, REFUGE_VAL_OVERLAP),
                                     (f'DrishtiGS-{task}', 'DrishtiGS', 'unseen', 101, []),
                                     (f'RIMONEDL-{task}', 'RIMONEDL', 'unseen', 485, [])):
        recs = {r['seed']: r for r in FD[f'W3- / {key} / {task}']}
        put(f'REFUGE-{task}', name, role, n, {s: dict(DSC=recs[s]['DSC'] / 100, IoU=recs[s]['IoU'] / 100) for s in SEEDS},
            FD_E, convention='mean over images without the 4 REFUGE-validation images that overlap the training data'
            if excl else 'mean over all images', exclude=excl)

# ---- training reference and recorded environment of every run
training, env = {}, {}
zf = zipfile.ZipFile(CORE_ZIP)
for n in sorted(zf.namelist()):
    if n.endswith('run_summary.json') and '__dino_lora__' in n and '/w3_checkpoints/' in n:
        s = json.loads(zf.read(n))
        c = json.loads(zf.read(n.replace('run_summary.json', 'config.json')))
        training.setdefault(s['dataset'], {})[str(s['seed'])] = dict(best_epoch=s['best_epoch'], best_val_dsc=s['best_val_dsc'],
                                                                     run_id=s['run_id'], max_epochs=c['epochs'])
        env[s['dataset']] = {k: c['environment'][k] for k in ('python', 'torch', 'torchvision', 'cuda', 'cudnn', 'gpu')}
for base in sorted(glob.glob(os.path.join(TH, 'kaggle_outputs', '*', 'raw', 'results_history'))):
    for d in sorted(glob.glob(os.path.join(base, '*__dino_lora__seed*'))):
        fs, fc = os.path.join(d, 'run_summary.json'), os.path.join(d, 'config.json')
        if not (os.path.isfile(fs) and os.path.isfile(fc)):
            continue
        s, c = json.load(open(fs)), json.load(open(fc))
        if s.get('mode') != 'train' or s['dataset'] not in ('ISIC2018', 'REFUGE-OD', 'REFUGE-OC'):
            continue
        tm = os.path.join(d, 'timing.json')
        er = json.load(open(tm)).get('epochs_run') if os.path.isfile(tm) else None
        if not (os.path.isfile(tm) and json.load(open(tm)).get('training_complete')):
            continue
        training.setdefault(s['dataset'], {})[str(s['seed'])] = dict(best_epoch=s['best_epoch'], best_val_dsc=s['best_val_dsc'],
                                                                     epochs_run=er, run_id=s['run_id'], max_epochs=c['epochs'])
        env[s['dataset']] = {k: c['environment'][k] for k in ('python', 'torch', 'torchvision', 'cuda', 'cudnn', 'gpu')}
for src in ref:
    assert src in training and len(training[src]) == 5, (src, sorted(training.get(src, {})))

out = dict(format='mad-dino-reference/1', model='MAD-DINO (code name dino_lora, W3-)', seed_order=SEEDS,
           metric_scale='fractions in [0, 1] (DSC, IoU); the notebook reports x 100',
           pipelines={'Kvasir': '8e403ebc63054da7', 'BUSI': '8e403ebc63054da7', 'ISIC2018': '8e403ebc63054da7',
                      'REFUGE-OD': '1efee822cb2061c2', 'REFUGE-OC': '1efee822cb2061c2'},
           note='Locked sets (PolypGen, BUS-BRA) were evaluated once per checkpoint in dedicated sessions; PH2 had been used '
                'in earlier project stages; see the thesis (Chapter 3) for the evidence status of each result.',
           results=ref, training=training, environment=env)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print('sources', {k: list(v) for k, v in ref.items()})
print('training', {k: sorted(v) for k, v in training.items()})
print('environment', env)
