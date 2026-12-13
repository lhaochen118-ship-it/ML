"""GPU-job launcher with the owner's queue rules (only for jobs that cannot run on CPU).

Per account (in order): RTX PRO 6000 only (owner 13/12 cancelled the L4 x4 rule; NvidiaL4 entry kept in GRANTS for reuse).
grant generalist-gaming-agent; one grant per push, set by build_kernel.py). A push refused for unaccepted competition
rules skips that shape on the account. If the session is not 4x L4 (the kernel's preflight
exits with ACCEL_MISMATCH = account has no L4 x4), request RTX PRO 6000 (NvidiaRtxPro6000) on the same account.
Queue rule: QUEUED longer than 20 min (L4) / 40 min (RTX PRO 6000) -> delete the queued kernel and push again;
after 3 such timeouts on one account, move to the next account. A real (non-mismatch) error stops the launcher.
Usage: python kgpu.py --job d3-gpu-mlp --accounts caohuyen74,duckzuykobip,nhannguyen24 --cmd "python ..."
Prints FINAL <status> <user/slug> on exit."""
import argparse, os, re, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = [("NvidiaRtxPro6000", 40)]  # owner 13/12: L4 rule cancelled, RTX PRO 6000 only


def env(u):
    e = dict(os.environ); e["KAGGLE_USERNAME"] = u
    e["KAGGLE_API_TOKEN"] = open(os.path.expanduser(f"~/.kaggle/tokens/{u}")).read().strip(); return e


def k(u, *args):
    r = subprocess.run(["kaggle", "kernels", *args], env=env(u), capture_output=True, text=True); return r.stdout + r.stderr


def status(u, ref):
    m = re.search(r"(complete|error|running|queued|cancel\w*)", k(u, "status", ref), re.I)
    return m.group(1).lower() if m else "unknown"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--job", required=True); ap.add_argument("--cmd", required=True)
    ap.add_argument("--accounts", required=True); ap.add_argument("--poll", type=int, default=60)
    a = ap.parse_args(); slug = f"research-v2-{a.job.lower()}"
    for u in a.accounts.split(","):
        ref = f"{u}/{slug}"; shapes = list(SHAPES); timeouts = 0
        while shapes and timeouts < 3:
            shape, limit = shapes[0]
            for attempt in range(3):  # a just-deleted slug can be briefly unavailable
                out = subprocess.run(["bash", os.path.join(HERE, "kpush.sh"), u, a.job, shape, a.cmd], capture_output=True, text=True)
                log("push", ref, shape, (out.stdout + out.stderr).strip().splitlines()[-1:])
                txt = (out.stdout + out.stderr).lower()
                if out.returncode == 0 and "error" not in txt:
                    break
                if "rules" in txt or "accept" in txt:  # grant competition not accepted on this account
                    break
                time.sleep(60)
            txt = (out.stdout + out.stderr).lower()
            if ("rules" in txt or "accept" in txt) and (out.returncode != 0 or "error" in txt):
                log(f"{u}: grant for {shape} not accepted -> next shape"); shapes.pop(0); continue
            if out.returncode != 0 or "error" in txt:
                log("push failed -> next account"); break
            t0 = time.time(); st = "queued"
            while True:
                time.sleep(a.poll); st = status(u, ref)
                if st == "queued" and time.time() - t0 > limit * 60:
                    timeouts += 1; log(f"queued > {limit} min (timeout {timeouts}/3) -> delete and re-push")
                    k(u, "delete", "-y", ref); time.sleep(10); break
                if st in ("complete", "error") or st.startswith("cancel"):
                    break
            if st == "queued":
                continue
            if st == "complete":
                log("FINAL complete", ref, shape); return 0
            d = tempfile.mkdtemp(); k(u, "output", ref, "-p", d, "-o", "-q")
            txt = "".join(open(os.path.join(r, f), errors="ignore").read() for r, _, fs in os.walk(d) for f in fs if f.endswith(".log"))
            shutil.rmtree(d, ignore_errors=True)
            if "ACCEL_MISMATCH" in txt:
                log(f"{u}: no {shape} session (ACCEL_MISMATCH) -> next shape"); shapes.pop(0); timeouts = 0; continue
            log("FINAL error", ref, shape, "(real error, not re-pushed; see kernel log)"); return 1
        log(f"{u}: giving up (timeouts={timeouts}, shapes left={len(shapes)}) -> next account")
    log("FINAL exhausted all accounts"); return 2


if __name__ == "__main__":
    sys.exit(main())
