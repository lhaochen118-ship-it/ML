"""Package one research_v2 job into a self-contained Kaggle kernel folder (no repo access needed on Kaggle).

The research_v2 tree (scripts/tests/common, outputs excluded) is embedded as a base64 tar inside the kernel
script. On Kaggle the script unpacks it, runs the job command, and copies outputs to /kaggle/working.

Usage:
  python build_kernel.py --job M2 --cmd "python MIRAGE/scripts/m2_synthetic.py --out /kaggle/working/MIRAGE" \
      --user <kaggle_username> [--gpu] --dest build/
  kaggle kernels push -p build/<job-slug>      # needs ~/.kaggle/kaggle.json of the account that runs this job
Account plan: see kaggle/README.md (one GPU job + at most 3 CPU jobs per account at a time).
"""
import argparse, base64, io, json, os, subprocess, tarfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GRANTS = {"NvidiaL4": "gemma-4-developer-agent", "NvidiaRtxPro6000": "generalist-gaming-agent"}

TEMPLATE = '''import base64, io, os, shutil, subprocess, sys, tarfile, time
ACCEL = "{accel}"
if ACCEL:  # preflight: Kaggle may silently give a different machine; fail fast so the launcher can react
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else ""
    names = [l for l in smi.strip().splitlines() if l.strip()]
    print("PREFLIGHT", ACCEL, names, "cpus", os.cpu_count(), flush=True)
    ok = (ACCEL == "NvidiaL4" and len(names) >= 4 and all("L4" in n for n in names)) or \\
         (ACCEL == "NvidiaRtxPro6000" and len(names) >= 1 and all("RTX PRO 6000" in n.upper() for n in names)) or \\
         (ACCEL not in ("NvidiaL4", "NvidiaRtxPro6000") and len(names) >= 1)
    if not ok:
        print("ACCEL_MISMATCH requested", ACCEL, "got", names, flush=True); sys.exit(3)
PAYLOAD = "{payload}"
os.makedirs("/kaggle/working/src", exist_ok=True)
_t = tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz")
try:
    _t.extractall("/kaggle/working/src", filter="data")
except TypeError:
    _t.extractall("/kaggle/working/src")
os.chdir("/kaggle/working/src")
os.environ["RESEARCH_COMMIT"] = "{commit}"
# Kaggle image packages are used as-is (versions are logged in run_metadata); pinned lock is for local reproduction.
t0 = time.time()
rc = subprocess.run({cmd!r}, shell=True).returncode
print("JOB {job} exit code", rc, "runtime_sec", round(time.time() - t0, 1))
sys.exit(rc)
'''


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for d, _, files in os.walk(ROOT):
            rel = os.path.relpath(d, ROOT)
            if any(part in ("outputs", "logs", "build", "__pycache__", "kaggle") for part in rel.split(os.sep)):
                continue
            for f in files:
                if f.endswith((".py", ".txt", ".yaml", ".json")) and f != "experiment_manifest.json":
                    tar.add(os.path.join(d, f), arcname=os.path.join(rel, f))
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--accel", default="", help="Kaggle machine_shape, e.g. NvidiaL4 (L4 x4) or NvidiaRtxPro6000")
    ap.add_argument("--dest", default=os.path.join(os.path.dirname(__file__), "build"))
    a = ap.parse_args()
    slug = f"research-v2-{a.job.lower()}"
    out = os.path.join(a.dest, slug)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "run.py"), "w") as f:
        f.write(TEMPLATE.format(accel=a.accel, payload=bundle(), cmd=a.cmd, job=a.job, commit=subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()))
    meta = {"id": f"{a.user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": a.gpu or bool(a.accel), "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    if a.accel:
        meta["machine_shape"] = a.accel
        # Owner-approved grant (13/12): exactly ONE grant per push, matching the requested shape; without it Kaggle
        # silently gives T4 or never schedules; two grants at once gave T4 x2 (HMM-Develop lesson A96).
        meta["competition_sources"] = [GRANTS[a.accel]] if a.accel in GRANTS else []
        # Kaggle refuses internet for these grant competitions on these accelerators (400 FAILED_PRECONDITION, 13/12);
        # the job needs none: code is embedded, lightgbm/torch/scipy are preinstalled.
        meta["enable_internet"] = False
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("built", out)


if __name__ == "__main__":
    main()
