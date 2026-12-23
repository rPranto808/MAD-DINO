# ======================================================================================================================
# [6] TRAINING RUNS AND AUTOMATIC EVALUATION (one process per run, one run per GPU)
# ======================================================================================================================
import re
RUNS_DIR, LOG_DIR, CFG_DIR = (os.path.join(OUTPUT_DIR, d) for d in ('runs', 'logs', 'run_configs'))
for _d in (RUNS_DIR, LOG_DIR, CFG_DIR):
    os.makedirs(_d, exist_ok=True)
REPORT_MARGIN_H = 0.35          # kept free at the end of the session for the result cells below
MIN_START_H = 0.25              # a run is started only if at least this much session time is left


def session_hours():
    return (time.time() - SESSION_START) / 3600


# ---------------------------------------------------------------- earlier session: reuse finished runs, resume the others
if PREVIOUS_OUTPUT:
    for _sub in ('runs', 'evaluations'):
        _src = os.path.join(PREVIOUS_OUTPUT, _sub)
        if os.path.isdir(_src):
            for _d in sorted(os.listdir(_src)):
                _dst = os.path.join(OUTPUT_DIR, _sub, _d)
                if not os.path.exists(_dst):
                    shutil.copytree(os.path.join(_src, _d), _dst)
                    print(f'copied from the earlier session: {_sub}/{_d}')

COMMON = dict(roots=ROOTS, protocol=PROTOCOL_OVERRIDES, debug=DEBUG, output_dir=OUTPUT_DIR, work_dir=WORK,
              strict_splits=STRICT_SPLITS, save_predictions=SAVE_PREDICTIONS, run_efficiency=True, tqdm_mininterval=30,
              allow_cpu=bool(SMOKE_TEST or M.STANDIN), resume=RESUME,
              dino_repo_path=EXTERNAL.get('dinov2_code'), dino_weights_path=EXTERNAL.get('dinov2_weights'),
              madgnet_repo_path=EXTERNAL.get('madgnet_code'))
JOBS = []
if MODE == 'train':
    for _seed in SEEDS:
        _name = f'{SOURCE_NAME}__dino_lora__seed{_seed}'
        _rd = os.path.join(RUNS_DIR, _name)
        _state = ('complete' if os.path.isfile(os.path.join(_rd, 'run_summary.json'))
                  else 'resume' if (RESUME and os.path.isfile(os.path.join(_rd, 'last_checkpoint.pth'))) else 'new')
        JOBS.append(dict(label=f'{SOURCE_NAME} seed {_seed}', name=_name, state=_state, kind='train',
                         cfg=dict(COMMON, run_name=_name, seed=int(_seed), source=SOURCE_SPEC, targets=TARGET_SPECS,
                                  epochs=EPOCHS)))
elif MODE == 'evaluate':
    _cks = [c for c in CHECKPOINTS if c]
    if not _cks:
        raise ValueError("MODE = 'evaluate' needs CHECKPOINTS")
    for _i, _cp in enumerate(_cks):
        if not os.path.isfile(_cp):
            raise FileNotFoundError(_cp)
        JOBS.append(dict(label=f'checkpoint {_i + 1}: {os.path.basename(os.path.dirname(_cp))}', name=f'evaluate_{_i + 1}',
                         state='new', kind='evaluate', cfg=dict(COMMON, source=SOURCE_SPEC, targets=TARGET_SPECS,
                                                               checkpoints=[_cp])))
else:
    raise ValueError(f"MODE must be 'train' or 'evaluate', got {MODE!r}")
print(f"Plan: {len(JOBS)} job(s) on {len(GPU_LIST) or 'the CPU'} device(s): " +
      ', '.join(f"{j['label']} [{j['state']}]" for j in JOBS))

_EPOCH_RE = re.compile(r'Epoch (\d+)/(\d+)\n  Train Loss: ([\d.]+) \| Val Loss: ([\d.]+) \| Val DSC: ([\d.]+).*?Best DSC: '
                       r'([\d.]+) @ epoch (\d+)', re.S)


def _tail(path, n=12):
    try:
        return ''.join(open(path, errors='replace').readlines()[-n:])
    except FileNotFoundError:
        return ''


def _progress(job):
    try:
        txt = open(job['log'], errors='replace').read()[-40000:]
    except FileNotFoundError:
        return 'starting'
    ep = _EPOCH_RE.findall(txt)
    steps = re.findall(r'^\[(\w+)\] (.+?) \.{2,} (\w+)', txt, re.M)
    parts = []
    if steps:
        parts.append(f'step [{steps[-1][0]}] {steps[-1][1]} {steps[-1][2]}')
    if ep:
        e = ep[-1]
        parts.append(f'epoch {e[0]}/{e[1]}: train loss {e[2]}, val DSC {e[4]} (best {e[5]} @ {e[6]})')
    return ' | '.join(parts) or 'running'


def _start(job, gpu):
    budget = SESSION_LIMIT_HOURS - REPORT_MARGIN_H - session_hours()
    cfg = dict(job['cfg'], time_budget_hours=round(max(budget, 0.05), 3),
               cpu_threads=max(1, (os.cpu_count() or 2) // max(1, len(GPU_LIST))))
    path = os.path.join(CFG_DIR, f"{job['name']}_{int(time.time())}.json")
    json.dump(cfg, open(path, 'w'), indent=1, default=str)
    job.update(config=path, log=os.path.join(LOG_DIR, f"{job['name']}.log"), gpu=gpu, start=time.time())
    env = dict(os.environ, PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    job['proc'] = subprocess.Popen([sys.executable, '-u', os.path.join(NB_DIR, 'mad_dino.py'), job['kind'], path],
                                   stdout=open(job['log'], 'a'), stderr=subprocess.STDOUT, env=env, cwd=NB_DIR)
    print(f"[{session_hours():5.2f} h] {'GPU ' + str(gpu) if gpu is not None else 'CPU'}: START {job['label']} "
          f"({job['state']}; time budget {cfg['time_budget_hours']:.2f} h)  log: {job['log']}", flush=True)


QUEUE = [j for j in JOBS if j['state'] != 'complete']
for _j in JOBS:
    if _j['state'] == 'complete':
        _j['outcome'] = 'complete (reused)'
SLOTS = GPU_LIST or [None]
ACTIVE = {s: None for s in SLOTS}
_last = 0
while QUEUE or any(ACTIVE.values()):
    for _s in SLOTS:
        _j = ACTIVE[_s]
        if _j is not None and _j['proc'].poll() is not None:
            _rc = _j['proc'].returncode
            _h = (time.time() - _j['start']) / 3600
            _txt = open(_j['log'], errors='replace').read()
            _done = re.findall(r'^RUN COMPLETE: .*$', _txt, re.M)
            _j['outcome'] = ('complete' if _rc == 0 else 'stopped by the session time (resumable)' if _rc == 3
                             else f'FAILED (exit {_rc})')
            print(f"[{session_hours():5.2f} h] {'GPU ' + str(_s) if _s is not None else 'CPU'}: END {_j['label']} -> "
                  f"{_j['outcome']} after {_h:.2f} h", flush=True)
            if _done:
                print('   ', _done[-1])
            if _rc not in (0, 3):
                print('   last lines of the log:\n' + _tail(_j['log'], 25))
            ACTIVE[_s] = None
        if ACTIVE[_s] is None and QUEUE:
            if SESSION_LIMIT_HOURS - REPORT_MARGIN_H - session_hours() < MIN_START_H:
                for _q in QUEUE:
                    _q['outcome'] = 'not started (session time): run the notebook again to continue'
                print(f'[{session_hours():5.2f} h] not enough session time left to start {len(QUEUE)} run(s)')
                QUEUE = []
            else:
                ACTIVE[_s] = QUEUE.pop(0)
                _start(ACTIVE[_s], _s)
    if time.time() - _last > 300 and any(ACTIVE.values()):
        _last = time.time()
        for _s, _j in ACTIVE.items():
            if _j is not None:
                print(f"[{session_hours():5.2f} h] {'GPU ' + str(_s) if _s is not None else 'CPU'} {_j['label']}: {_progress(_j)}",
                      flush=True)
    time.sleep(5 if any(ACTIVE.values()) else 0.1)

RUN_TABLE = pd.DataFrame([dict(job=j['label'], kind=j['kind'], outcome=j.get('outcome', 'not run'), log=j.get('log', ''))
                          for j in JOBS])
display(RUN_TABLE)
RUN_TABLE.to_csv(os.path.join(OUTPUT_DIR, 'run_table.csv'), index=False)
_failed = [j for j in JOBS if str(j.get('outcome', '')).startswith('FAILED')]
if _failed:
    print(f'{len(_failed)} job(s) FAILED: see their logs above. The result cells below use the finished runs only.')
print('[6] Runs ............................... DONE')
