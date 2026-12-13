"""Run metadata helper: package versions, hardware, runtime, commit hash, command line, peak RAM.

Usage:
    from runmeta import RunRecorder
    with RunRecorder("D1", out_dir) as rec:
        ...
        rec.extra["note"] = "..."
Writes <out_dir>/run_metadata_<job>.json.
"""
import json, os, platform, resource, subprocess, sys, time, datetime, importlib

PKGS = ["numpy", "scipy", "sklearn", "pandas", "matplotlib", "statsmodels", "lightgbm"]


def _versions():
    out = {"python": sys.version.split()[0]}
    for p in PKGS:
        try:
            out[p] = importlib.import_module(p).__version__
        except Exception:
            out[p] = None
    return out


def _commit():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(["git", "-C", here, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return os.environ.get("RESEARCH_COMMIT")  # set by kaggle/build_kernel.py


class RunRecorder:
    def __init__(self, job, out_dir, seed=None, extra=None):
        self.job, self.out_dir, self.seed = job, out_dir, seed
        self.extra = dict(extra or {})

    def __enter__(self):
        os.makedirs(self.out_dir, exist_ok=True)
        self.t0 = time.time()
        self.start = datetime.datetime.now(datetime.timezone.utc).isoformat()
        return self

    def __exit__(self, exc_type, exc, tb):
        os.makedirs(self.out_dir, exist_ok=True)
        meta = {
            "job": self.job,
            "status_of_run": "error" if exc_type else "finished",
            "error": repr(exc) if exc else None,
            "start_utc": self.start,
            "runtime_sec": round(time.time() - self.t0, 2),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "command_line": " ".join([sys.executable] + sys.argv),
            "commit_hash_at_run": _commit(),
            "seed": self.seed,
            "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                          "cpu_count": os.cpu_count(), "gpu": None},
            "packages": _versions(),
            "extra": self.extra,
        }
        with open(os.path.join(self.out_dir, f"run_metadata_{self.job}.json"), "w") as f:
            json.dump(meta, f, indent=2)
        return False
