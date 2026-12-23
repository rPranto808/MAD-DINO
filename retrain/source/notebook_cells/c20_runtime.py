# ======================================================================================================================
# [10] RUNTIME, GPU MEMORY AND MODEL SIZE
# ======================================================================================================================
_rt = []
for _d in sorted(glob.glob(os.path.join(OUTPUT_DIR, 'runs', f'{SOURCE_NAME}__dino_lora__seed*'))):
    _tm, _ef, _vm = (os.path.join(_d, *p) for p in (('timing.json',), ('tables', 'efficiency.json'), ('validation_metrics.json',)))
    if not os.path.isfile(_tm):
        continue
    _t = json.load(open(_tm)); _e = json.load(open(_ef)) if os.path.isfile(_ef) else {}
    _v = json.load(open(_vm)) if os.path.isfile(_vm) else {}
    _rt.append(dict(run=os.path.basename(_d), epochs_run=_t.get('epochs_run'), best_epoch=_v.get('best_epoch'),
                    train_h=round(_t.get('total_train_time_s', 0) / 3600, 3),
                    epochs_total_h=round(_t.get('total_epoch_time_s', 0) / 3600, 3),
                    mean_epoch_s=round(_t.get('mean_epoch_time_s', 0), 1), peak_train_mem_GB=round(_t.get('peak_train_mem_GB', 0), 2),
                    run_wall_h=round(_t.get('process_wall_time_s', 0) / 3600, 3), params_M=round(_e.get('params_M', 0), 3),
                    trainable_M=round(_e.get('trainable_M', 0), 3), GFLOPs=round(_e.get('GFLOPs_inference', 0), 2),
                    latency_ms=round(_e.get('latency_ms_median', 0), 2), peak_infer_mem_MB=_e.get('peak_infer_mem_MB'),
                    gpu=_e.get('gpu')))
RUNTIME = pd.DataFrame(_rt)
if len(RUNTIME):
    display(RUNTIME)
    RUNTIME.to_csv(os.path.join(RES_DIR, 'runtime_and_efficiency.csv'), index=False)
    print(f"Total GPU time of the runs: {RUNTIME.run_wall_h.sum():.2f} h (wall time of {len(RUNTIME)} run processes); "
          f"session wall time so far {session_hours():.2f} h")
try:
    print(subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                          '--format=csv'], capture_output=True, text=True, timeout=20).stdout)
except Exception:
    pass
print('[10] Runtime ........................... DONE')
