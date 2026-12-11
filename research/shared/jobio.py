"""jobio: common job contract for every ML research job (runs on Kaggle CPU sessions, smoke-tested locally).

Contract (the launcher `ops/kq.py` relies on it):
  * entry script is called as  `python <entry>.py '<cfg json>'`; cfg["out"] is the output dir (Kaggle: /kaggle/working/out)
  * the job function `main(cfg, out) -> dict` returns the gate verdict:
        {"status": "PASS"|"FAIL"|"BLOCKED", "criteria": {...}, "evidence": {...}, "decision": "<text>"}
  * jobio writes out/gate.json (verdict), out/meta.json LAST (provenance: cfg, env, timing, host, git commit)
  * on exception: prints "JOB_FAILED" + traceback, writes out/error.json, exit code 1  (launcher -> CODE_FAIL, never blind re-push)
  * heartbeat line "[hb] <utc> stage=<s> elapsed=<s> rss=<MB>" every HB_S seconds (HMM-OPS-63)
  * pmap(): process-parallel map over independent items (seeds, regimes) using all vCPUs, BLAS threads pinned
    to 1 per worker (HMM-GAP-13), deterministic result order, BrokenProcessPool -> rerun the rest sequentially
    (HMM-OPS-62). Every item must seed its own RNG from the item itself -> bit-identical to a serial run.
"""
import os, sys, json, time, platform, threading, traceback, hashlib

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # workers of pmap: 1 BLAS thread each; set before numpy import

HB_S = int(os.environ.get("JOBIO_HB_S", "300"))
STAGE = {"stage": "init", "t0": time.time()}


def stage(name):
    STAGE["stage"] = name
    print(f"[stage] {time.strftime('%H:%M:%S', time.gmtime())} {name} (+{time.time() - STAGE['t0']:.1f}s)", flush=True)


def _rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return -1


def _heartbeat():
    while True:
        time.sleep(HB_S)
        print(f"[hb] {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} stage={STAGE['stage']} "
              f"elapsed={time.time() - STAGE['t0']:.0f}s peak_rss={_rss_mb():.0f}MB", flush=True)


def _worker_init():
    try:                                   # OOM killer takes a worker, not the parent (HMM-OPS-62)
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass


def n_workers():
    return max(1, int(os.environ.get("JOBIO_WORKERS", os.cpu_count() or 1)))


def pmap(fn, items, workers=None, chunksize=1):
    """ordered parallel map; fn must be a top-level (picklable) function"""
    items = list(items)
    w = min(workers or n_workers(), len(items)) if items else 1
    if w <= 1:
        return [fn(x) for x in items]
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    res = [None] * len(items)
    done = [False] * len(items)
    try:
        with ProcessPoolExecutor(max_workers=w, initializer=_worker_init) as ex:
            for i, r in enumerate(ex.map(fn, items, chunksize=chunksize)):
                res[i] = r
                done[i] = True
    except BrokenProcessPool:
        print(f"[pmap] BrokenProcessPool after {sum(done)}/{len(items)} items: finishing sequentially", flush=True)
        for i, x in enumerate(items):
            if not done[i]:
                res[i] = fn(x)
    return res


def sha256_of(obj):
    """stable hash of a JSON-able object or bytes (split hashes, configs)"""
    if isinstance(obj, (bytes, bytearray)):
        b = bytes(obj)
    else:
        b = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(b).hexdigest()


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def dump(path, obj):
    """atomic JSON write (tmp + replace inside the same dir: /kaggle/tmp vs /kaggle/working, HMM-OPS-16)"""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_jsonable, sort_keys=False)
    os.replace(tmp, path)


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count(),
            "workers": n_workers(), "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))}
    for m in ("numpy", "scipy", "sklearn", "pandas", "catboost", "openml", "cvxpy"):
        try:
            mod = __import__(m)
            info[m] = getattr(mod, "__version__", "?")
        except Exception:
            info[m] = None
    return info


def run(main):
    """entry wrapper: run(main) at the bottom of every job script"""
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    out = cfg.setdefault("out", os.path.abspath("out"))
    os.makedirs(out, exist_ok=True)
    threading.Thread(target=_heartbeat, daemon=True).start()
    t0 = STAGE["t0"] = time.time()
    print(f"JOB_START {cfg.get('job')} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} workers={n_workers()}",
          flush=True)
    try:
        verdict = main(cfg, out)
        if not isinstance(verdict, dict) or verdict.get("status") not in ("PASS", "FAIL", "BLOCKED"):
            raise ValueError(f"job must return a verdict dict with status PASS/FAIL/BLOCKED, got {verdict!r}")
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        print("JOB_FAILED", flush=True)
        dump(os.path.join(out, "error.json"), {"job": cfg.get("job"), "traceback": tb,
                                                "elapsed_s": time.time() - t0, "stage": STAGE["stage"]})
        sys.exit(1)
    verdict.setdefault("job", cfg.get("job"))
    dump(os.path.join(out, "gate.json"), verdict)
    meta = {"job": cfg.get("job"), "status": verdict["status"], "cfg": cfg, "env": env_info(),
            "commit": cfg.get("commit") or os.environ.get("ML_COMMIT"), "started_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "elapsed_s": round(time.time() - t0, 2),
            "peak_rss_mb": round(_rss_mb(), 1)}
    dump(os.path.join(out, "meta.json"), meta)           # written LAST: its presence == job finished cleanly
    print(f"JOB_DONE {cfg.get('job')} gate={verdict['status']} elapsed={meta['elapsed_s']}s", flush=True)
