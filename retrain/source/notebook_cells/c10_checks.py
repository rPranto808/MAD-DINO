# ======================================================================================================================
# [5] MODEL SELF-CHECKS
# ======================================================================================================================
if not M.STANDIN:
    M.DINO_REPO_PATH, M.DINO_WEIGHTS_PATH = EXTERNAL['dinov2_code'], EXTERNAL['dinov2_weights']
_dev = torch.device(f'cuda:{GPU_LIST[0]}') if GPU_LIST else torch.device('cpu')
M.seed_everything(0)
_m = M.build_model()
SELF_CHECKS = M.self_checks(_m, _dev)
_s = SELF_CHECKS['structure']
print(f"Parameters: {_s['total']:,} total | {_s['trainable']:,} trainable = decoder {_s['decoder']:,} + LoRA {_s['lora']:,} "
      f"({_s['lora_tensors']} LoRA matrices) | verified study values: {M.VERIFIED_COUNTS['trainable']:,} trainable, "
      f"{M.VERIFIED_COUNTS['total']:,} total")
print(f"LoRA identity at initialisation: max |difference| = {SELF_CHECKS['lora_identity_max_abs_diff']} "
      f"({SELF_CHECKS['lora_wrapped_blocks']} blocks wrapped)")
print(f"Output shapes: {SELF_CHECKS['output_shapes']} | loss finite: {SELF_CHECKS['loss_finite']} | gradients only on LoRA "
      f"and decoder: {SELF_CHECKS['gradients_only_on_lora_and_decoder']} | checkpoint round trip exact: "
      f"{SELF_CHECKS['checkpoint_round_trip_exact']}")
json.dump(SELF_CHECKS, open(os.path.join(OUTPUT_DIR, 'model_self_checks.json'), 'w'), indent=1, default=str)
if not M.STANDIN and not DEVIATIONS and (_s['trainable'] != M.VERIFIED_COUNTS['trainable'] or
                                         _s['total'] != M.VERIFIED_COUNTS['total']):
    raise RuntimeError('parameter counts differ from the verified MAD-DINO counts')
if not SELF_CHECKS['ok']:
    raise RuntimeError(f'model self-checks failed: {SELF_CHECKS}')
del _m
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print('[5] Model self-checks .................. PASS')
