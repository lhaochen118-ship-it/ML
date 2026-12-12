"""Package one research_v1 job into a self-contained Kaggle kernel folder (no repo access needed on Kaggle).

The research_v1 tree (scripts/tests/common, outputs excluded) is embedded as a base64 tar inside the kernel
script. On Kaggle the script unpacks it, runs the job command, and copies outputs to /kaggle/working.

Usage:
  python build_kernel.py --job M2 --cmd "python MIRAGE/scripts/m2_synthetic.py --out /kaggle/working/MIRAGE" \
      --user <kaggle_username> [--gpu] --dest build/
  kaggle kernels push -p build/<job-slug>      # needs ~/.kaggle/kaggle.json of the account that runs this job
Account plan: see kaggle/README.md (one GPU job + at most 3 CPU jobs per account at a time).
"""
import argparse, base64, io, json, os, subprocess, tarfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEMPLATE = '''import base64, io, os, subprocess, sys, tarfile, time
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
    ap.add_argument("--dest", default=os.path.join(os.path.dirname(__file__), "build"))
    a = ap.parse_args()
    slug = f"research-v1-{a.job.lower()}"
    out = os.path.join(a.dest, slug)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "run.py"), "w") as f:
        f.write(TEMPLATE.format(payload=bundle(), cmd=a.cmd, job=a.job, commit=subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()))
    meta = {"id": f"{a.user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": a.gpu, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("built", out)


if __name__ == "__main__":
    main()
