"""Largest-batch-size fallback for GPU training (owner request, research_v2).

Tries batch sizes from a descending ladder (default 512, 500, 450, 400, ...) and keeps the first one that survives
both a probe step and the full training run; on CUDA OOM it frees memory and falls back to the next size.

Scientific note: batch size changes the optimisation path, so the chosen size is recorded (run metadata `extra`)
and must be **locked** for confirmatory runs (pass ladder=[locked_size]). Larger batch = fewer optimizer steps per
epoch; it is the fastest choice only when the GPU is the bottleneck, which is not true for small tabular data.
"""
DEFAULT_LADDER = [512, 500, 450, 400, 350, 300, 256, 200, 150, 128, 100, 64, 32, 16, 8]


def is_oom(err):
    msg = str(err).lower()
    name = type(err).__name__
    return name in ("OutOfMemoryError",) or "out of memory" in msg or "cublas_status_alloc_failed" in msg \
        or "cudnn_status_not_supported" in msg and "memory" in msg


def _free():
    try:
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def fit_with_batch_fallback(train_fn, n_train=None, ladder=None, probe_fn=None, log=print):
    """train_fn(batch_size) -> result. probe_fn(batch_size) (optional) runs one fwd/bwd step cheaply first.
    Returns (result, batch_size_used, tried) where tried lists (size, outcome)."""
    ladder = list(ladder or DEFAULT_LADDER)
    if n_train is not None:  # a batch larger than the data set is pointless; keep order, cap at n_train
        capped = [b for b in ladder if b <= n_train]
        ladder = capped if capped else [n_train]
    tried = []
    for bs in ladder:
        try:
            if probe_fn is not None:
                probe_fn(bs)
            res = train_fn(bs)
            tried.append((bs, "ok"))
            return res, bs, tried
        except Exception as e:  # noqa: BLE001 - re-raised unless OOM
            if not is_oom(e):
                raise
            tried.append((bs, "oom"))
            log(f"[batchsize] OOM at {bs}, falling back")
            _free()
    raise RuntimeError(f"no batch size in ladder fits: {tried}")
