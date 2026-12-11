"""kq: Kaggle launcher for the ML research tracks (SRRG / CISIR / GCMR).

Inherited from Quantization-AI `research/ops/kq.py` + `experiments/qlab/orchestrate.py`; every rule cites its lesson ID
(lessons live in ../experience_faults, ../experience_good, ../quy_tac_van_hanh).

  * Tokens ONLY from env ML_ACC (space separated, owner's order). Never written to disk/repo/memory. Usernames are
    resolved live and kept outside the repo (WORK/users.json); everything in the repo uses aliases kNN (QL-A31/A55).
  * All compute on Kaggle CPU sessions (owner 11/12: "đẩy hết công việc lên CPU của kaggle"). GPU jobs (if any) only on
    RTX PRO 6000 (owner 11/12: every account uses RTX for GPU): machine_shape NvidiaRtxPro6000 + competition grant,
    internet off (QL-A18, HMM-OPS-02/04).
  * Fill one account (2 GPU + 5 CPU) before the next (T6/T7). A freed slot is refilled in the same cycle (<= POLL s, rule 4.5).
  * Plans are re-read every cycle (research/*/plan_w*.json): a wave-2 plan written while wave 1 runs is picked up
    at once; a job starts as soon as ALL its deps have gate PASS (T10, no wave barrier). A dep with gate FAIL/BLOCKED
    makes the job SKIPPED (terminal, reason recorded; registry: no job on failed dependencies).
  * One process-wide API gate >= 1.6 s between calls; 429 -> every call pauses 90 s, job not failed (QL-A49, HMM-OPS-32).
  * Single instance (flock) (HMM-OPS-39). Refuses to start with 0 accounts (QL-A57).
  * Slot counts synced with Kaggle at start: kernels of the account that ran in the last 13 h are status-checked, so
    sessions used by OTHER projects on shared accounts are counted (QL-A59). "Maximum ... session count" PUSHFAIL ->
    account/kind cools 5 min, not a try (HMM-OPS-07).
  * QR-A01: an account not yet proven for a kind gets at most 1 in-flight job of that kind (the job itself is the probe);
    proven once a job RUNs. CPU QUEUED > 15 min on an unproven account / > 30 min on a proven one -> cancel (only when
    surely QUEUED), account/kind cooled 2 h, job re-routed. RTX QUEUED > 35 min -> cancel, re-push; 5 times on one
    account -> move to another account (rule lần 4, MOVE-ACC).
  * Success is read from the output (meta.json written last), never from the Kaggle status (HMM-OPS-11).
    Failure classes: CODE (JOB_FAILED / Traceback) -> stop, wait for a fix; re-armed automatically when the job's code
    bundle hash changes. INFRA (no output, NO_GPU, cancelled) -> re-push, max 3. Never blind re-push (QL-A20, HMM-GAP-1).
  * "unknown" status never triggers a destructive action (HMM-OPS-47).
  * After every finished job: results anonymised, git add/commit/push (QL-A57: results never only in scratch).
Usage:  ML_ACC="tok1 tok2 ..." python3 ops/kq.py loop|once|status|users|sync
Env: ML_TRACKS (comma list of released tracks), ML_WORK (state dir, default scratch), ML_POLL (30), ML_NO_GIT=1 (tests), ML_KAGGLE (CLI path, tests use a mock)."""
import os, sys, json, time, base64, io, tarfile, subprocess, threading, re, glob, hashlib, fcntl, calendar, shutil

ROOT = os.environ.get("ML_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("ML_WORK", "/tmp/claude-0/s/163623780589/scratchpad/kqwork")
STATE = os.path.join(WORK, "state.json")
ANON_STATE = os.path.join(ROOT, "ops", "state_anon.json")
EVLOG = os.path.join(WORK, "events.log")
KAGGLE = os.environ.get("ML_KAGGLE", "kaggle")
GAP = float(os.environ.get("ML_API_GAP", "1.6"))
POLL = float(os.environ.get("ML_POLL", "30"))
MAXG, MAXC = 2, 5
RTX_TIMEOUT = 2100                       # 35 min (owner rule, QL-A30)
CPU_TIMEOUT, CPU_TIMEOUT_UNPROVEN = 1800, 900
COOL_SLOT, COOL_BAD = 300, 7200
MAX_INFRA = 3
SCRIPT_MAX = 900_000                     # HMM-OPS-09: script > ~1 MiB -> 400 at SaveKernel
ACTIVE = ("PUSHED", "QUEUED", "RUNNING")
TERMINAL = ("PASS", "FAIL", "BLOCKED", "SKIPPED")
_last = [0.0]
_pause = [0.0]
_lock = threading.Lock()


def now():
    return time.time()


def ev(msg):
    os.makedirs(WORK, exist_ok=True)
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg
    print(line, flush=True)
    with open(EVLOG, "a") as f:
        f.write(line + "\n")


def kg(token, *args, timeout=180):
    """one Kaggle CLI call behind the process-wide gap; 429 -> all calls pause 90 s, retry (max 3)"""
    env = {k: v for k, v in os.environ.items() if k not in ("ML_ACC", "KAGGLE_USERNAME", "KAGGLE_KEY")}
    env["KAGGLE_API_TOKEN"] = token
    rc, out = 1, ""
    for _ in range(4):
        with _lock:
            w = max(_last[0] + GAP, _pause[0]) - now()
            if w > 0:
                time.sleep(w)
            try:
                r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, timeout=timeout, env=env)
                out, rc = r.stdout + r.stderr, r.returncode
            except subprocess.TimeoutExpired:
                out, rc = "TIMEOUT", 124
            _last[0] = now()
            if "429" in out and "Too Many" in out:
                _pause[0] = now() + 90
                ev("429 from Kaggle: all API calls pause 90 s")
                continue
        return rc, out
    return rc, out


# ---------------------------------------------------------------- accounts
def accounts():
    toks = os.environ.get("ML_ACC", "").split()
    if not toks:
        sys.exit("ML_ACC empty: refuse to run with 0 accounts (QL-A57)")
    cache_f = os.path.join(WORK, "users.json")
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    accs = []
    for i, t in enumerate(toks):
        key = hashlib.sha256(t.encode()).hexdigest()[:16]
        if not cache.get(key):
            rc, out = kg(t, "config", "view")
            m = re.search(r"username:\s*(\S+)", out)
            cache[key] = m.group(1) if m else None
            if not cache[key]:
                ev(f"ACCOUNT k{i + 1:02d}: cannot resolve username (rc={rc}); skipped")
        accs.append({"alias": f"k{i + 1:02d}", "user": cache[key], "token": t})
    os.makedirs(WORK, exist_ok=True)
    json.dump(cache, open(cache_f, "w"))
    return [a for a in accs if a["user"]]


def health_load():
    f = os.path.join(WORK, "health.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def health_save(h):
    json.dump(h, open(os.path.join(WORK, "health.json"), "w"), indent=1)


# ---------------------------------------------------------------- plans / state
def load_plans():
    jobs, seen = [], set()
    allow = os.environ.get("ML_TRACKS", "").split(",") if os.environ.get("ML_TRACKS") else None
    for p in sorted(glob.glob(os.path.join(ROOT, "research", "*", "plan_w*.json"))):
        if allow is not None and os.path.basename(os.path.dirname(p)) not in allow:
            continue                                 # track not released yet (code still being written/tested)
        try:
            for j in json.load(open(p)):
                if j["id"] in seen:
                    ev(f"PLAN_DUP {j['id']} in {os.path.relpath(p, ROOT)} ignored")
                    continue
                seen.add(j["id"])
                jobs.append(j)
        except (ValueError, KeyError, OSError) as e:
            ev(f"PLAN_BAD {os.path.relpath(p, ROOT)}: {e}")        # a half-written plan never kills the loop
    return jobs


def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save_state(st, accs):
    os.makedirs(WORK, exist_ok=True)
    json.dump(st, open(STATE + ".tmp", "w"), indent=1)
    os.replace(STATE + ".tmp", STATE)
    alias = {a["user"]: a["alias"] for a in accs}
    anon = {jid: {k: (alias.get(v, "k??") if k == "owner" else v) for k, v in s.items()
                  if k not in ("log_tail", "bundle_hash")} for jid, s in st.items() if not jid.startswith("_")}
    os.makedirs(os.path.dirname(ANON_STATE), exist_ok=True)
    json.dump(anon, open(ANON_STATE, "w"), indent=1, sort_keys=True)


def slug(jid):
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9-]", "-", ("ml-" + jid).lower()))[:50].strip("-")


# ---------------------------------------------------------------- bundle / kernel
BUNDLE_EXT = (".py", ".json", ".md", ".csv", ".txt")
SKIP_EXT = (".pdf", ".zip", ".pyc", ".png", ".jpg", ".xlsx", ".gz")


def bundle_files(job):
    files = []
    for rel in ["research/shared"] + job["code_dirs"]:
        for f in sorted(glob.glob(os.path.join(ROOT, rel, "**", "*"), recursive=True)):
            if (os.path.isfile(f) and "__pycache__" not in f and not f.endswith(SKIP_EXT)
                    and os.path.getsize(f) < 2_000_000):     # extension-less files too (SHA256SUMS: ML-20261211-3)
                files.append(f)
    for dj in job.get("deps", []) + job.get("deps_terminal", []):   # small outputs of the deps (gate.json, manifests, csv)
        trk = dj.split("-")[0]
        d = os.path.join(ROOT, "research", trk, "results", dj, "out")
        for f in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
            if os.path.isfile(f) and f.endswith(BUNDLE_EXT) and os.path.getsize(f) < 1_000_000:
                files.append(f)
    return files


def code_hash(job):
    h = hashlib.sha256()
    for f in bundle_files(job):
        if "/results/" in f:
            continue
        h.update(os.path.relpath(f, ROOT).encode())
        h.update(open(f, "rb").read())
    h.update(json.dumps(job.get("cfg", {}), sort_keys=True).encode())
    return h.hexdigest()[:16]


def code_bundle(job):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        for f in bundle_files(job):
            tf.add(f, arcname=os.path.relpath(f, ROOT))
    return base64.b64encode(buf.getvalue()).decode()


BOOT = r'''# kq bootstrap (auto-generated). job: __JID__
import os, sys, json, base64, io, tarfile, subprocess, time
print("KQ_START", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cpus", os.cpu_count(), flush=True)
if __GPU__:
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60)
        print(r.stdout, flush=True)
        ok = r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        ok = False
    if not ok:
        print("KQ_NO_GPU", flush=True); sys.exit(3)
src = "/kaggle/working/src"
os.makedirs(src, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz").extractall(src)
PIPS = __PIPS__
if PIPS:
    for k in range(3):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIPS], capture_output=True, text=True)
        print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
        if r.returncode == 0:
            break
        time.sleep(20)
cfg = __CFG__
cfg["out"] = "/kaggle/working/out"
cfg["deps_out"] = {d: os.path.join(src, "research", d.split("-")[0], "results", d, "out") for d in __DEPS__}
cmd = [sys.executable, os.path.join(src, __ENTRY__), json.dumps(cfg)]
env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(src, d) for d in __PATHS__]), ML_SRC=src)
rc = subprocess.call(cmd, env=env)
print("KQ_EXIT", rc, flush=True)
import shutil
shutil.rmtree(src, ignore_errors=True)          # keep the output small: only out/ + the log are downloaded
sys.exit(rc)
'''


def meta_for(job, owner, shape):
    gpu = shape == "rtx"
    return {"id": f"{owner}/{slug(job['id'])}", "title": slug(job["id"]), "code_file": "script.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": gpu,
            "enable_tpu": False, "enable_internet": not gpu,
            "dataset_sources": job.get("datasets", []), "kernel_sources": [], "model_sources": [],
            "competition_sources": ["generalist-gaming-agent"] if gpu else [],
            **({"machine_shape": "NvidiaRtxPro6000"} if gpu else {})}


def build(job, owner, shape, commit):
    d = os.path.join(WORK, "kernels", job["id"])
    os.makedirs(d, exist_ok=True)
    cfg = dict(job.get("cfg", {}), commit=commit, plan_id=job["id"])
    src = BOOT.replace("__JID__", job["id"]).replace("__GPU__", repr(shape == "rtx")) \
        .replace("__CFG__", repr(cfg)).replace("__ENTRY__", repr(job["entry"])) \
        .replace("__DEPS__", repr(job.get("deps", []) + job.get("deps_terminal", []))) \
        .replace("__PATHS__", repr(["research/shared"] + job["code_dirs"])).replace("__PIPS__", repr(job.get("pip", [])))
    src = "BUNDLE = " + repr(code_bundle(job)) + "\n" + src
    if len(src) > SCRIPT_MAX:
        raise ValueError(f"script {len(src)} B > {SCRIPT_MAX} (HMM-OPS-09): move payload to a dataset")
    compile(src, "script.py", "exec")
    open(os.path.join(d, "script.py"), "w").write(src)
    meta = meta_for(job, owner, shape)
    assert meta["competition_sources"] in ([], ["generalist-gaming-agent"])      # HMM-OPS-02: one grant max
    assert not (meta["enable_gpu"] and meta["enable_internet"])                    # HMM-OPS-04
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    return d


# ---------------------------------------------------------------- scheduling
def in_flight(st, user, kind):
    n = sum(1 for jid, s in st.items() if not jid.startswith("_") and s.get("owner") == user
            and s.get("status") in ACTIVE and s.get("kind") == kind)
    ext = st.get("_external", {}).get(user, {}).get(kind, 0)           # sessions of other projects (QL-A59)
    return n + ext


def pick(accs, st, health, kind, avoid=()):
    cap = MAXG if kind == "gpu" else MAXC
    for a in accs:                                    # owner's order: fill one account first (T7)
        if a["alias"] in avoid:
            continue
        h = health.get(a["alias"], {})
        if h.get(f"cool_{kind}", 0) > now():
            continue
        n = in_flight(st, a["user"], kind)
        if not h.get(f"proven_{kind}") and n >= 1:
            continue                                  # QR-A01: unproven account -> 1 probe job at a time
        if n < cap:
            return a
    return None


def dep_state(job, st):
    """'ok' | 'wait' | ('skip', reason)"""
    for dj in job.get("deps", []):
        s = st.get(dj, {}).get("status")
        if s == "PASS":
            continue
        if s in ("FAIL", "BLOCKED", "SKIPPED"):
            return ("skip", f"dep {dj} = {s}")
        return "wait"
    for dj in job.get("deps_terminal", []):          # e.g. K7 final synthesis: waits for terminal, not PASS
        if st.get(dj, {}).get("status") not in TERMINAL:
            return "wait"
    return "ok"


def git_head():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=30).stdout.strip()
    except Exception:
        return None


def push(job, accs, st, health):
    for _ in range(len(accs)):
        r = _push_once(job, accs, st, health)
        if r != "retry":
            return r
    return False


def _push_once(job, accs, st, health):
    kind = "gpu" if job.get("kind") == "gpu" else "cpu"
    s = st.setdefault(job["id"], {"status": "TODO", "kind": kind})
    a = pick(accs, st, health, kind, avoid=s.get("avoid", []))
    if a is None and s.get("avoid"):
        if all(x["alias"] in s["avoid"] for x in accs):      # every account avoided -> allow all again
            s["avoid"] = []
        return False
    if a is None:
        return False
    shape = "rtx" if kind == "gpu" else "cpu"
    try:
        d = build(job, a["user"], shape, git_head())
    except Exception as e:
        ev(f"BUILD_FAIL {job['id']}: {e}")
        s.update(status="CODE_FAIL", reason=f"build: {e}", bundle_hash=code_hash(job))
        return False
    rc, out = kg(a["token"], "kernels", "push", "-p", d, timeout=600)
    low = out.lower()
    if rc != 0 or "successfully" not in low or re.search(r"not valid|invalid .*source", out, re.I):
        ev(f"PUSHFAIL {job['id']} {a['alias']} rc={rc} {out.strip()[-300:]}")
        h = health.setdefault(a["alias"], {})
        if "maximum" in low and "session" in low:     # slot full (maybe another project): not a try (HMM-OPS-07)
            h[f"cool_{kind}"] = now() + COOL_SLOT
            return "retry"
        if re.search(r"must accept", out, re.I):      # account/grant problem: owner must act (HMM-OPS-05)
            h[f"cool_{kind}"] = now() + 10 ** 9
            ev(f"OWNER_ACTION {a['alias']} must accept competition rules for {kind}; account excluded for {kind}")
            return "retry"
        if re.search(r"not valid|invalid .*source", out, re.I):
            s.update(status="CODE_FAIL", reason="config: " + out.strip()[-200:], bundle_hash=code_hash(job))
            return False
        h[f"cool_{kind}"] = now() + 60
        return "retry"
    s.update(kind=kind, owner=a["user"], slug=slug(job["id"]), status="PUSHED", pushed_at=now(),
             tries=s.get("tries", 0) + 1, track=job.get("track"), wave=job.get("wave"),
             bundle_hash=code_hash(job), shape=shape)
    for k in ("started_at", "finished_at", "kaggle_state", "reason"):
        s.pop(k, None)
    ev(f"PUSH {job['id']} -> {a['alias']} ({shape}) try {s['tries']}")
    return True


def parse_status(out):
    m = re.search(r'has status "?(?:KernelWorkerStatus\.)?([A-Za-z_]+)', out)   # HMM-OPS-13
    return m.group(1).upper() if m else "UNKNOWN"


def cancel(a, s):
    rc, out = kg(a["token"], "kernels", "delete", f"{s['owner']}/{s['slug']}", "-y")
    return rc == 0


def poll(job, accs, st, health):
    s = st[job["id"]]
    a = next((x for x in accs if x["user"] == s.get("owner")), None)
    if a is None:
        return
    rc, out = kg(a["token"], "kernels", "status", f"{s['owner']}/{s['slug']}")
    stt = parse_status(out)
    t = now()
    h = health.setdefault(a["alias"], {})
    kind = s["kind"]
    if stt == "RUNNING":
        if s["status"] != "RUNNING":
            s["started_at"] = t
            ev(f"RUNNING {job['id']} on {a['alias']} (queued {t - s['pushed_at']:.0f}s)")
        s["status"] = "RUNNING"
        h[f"proven_{kind}"] = True
    elif stt == "QUEUED":
        s["status"] = "QUEUED"
        waited = t - s["pushed_at"]
        lim = RTX_TIMEOUT if kind == "gpu" else (CPU_TIMEOUT if h.get(f"proven_{kind}") else CPU_TIMEOUT_UNPROVEN)
        if waited > lim:                                     # surely QUEUED -> cancel + re-route
            if cancel(a, s):
                s["status"] = "TODO"
                s.setdefault("queue_cancels", {})
                s["queue_cancels"][a["alias"]] = s["queue_cancels"].get(a["alias"], 0) + 1
                if kind == "cpu":
                    h[f"cool_{kind}"] = t + COOL_BAD
                    s.setdefault("avoid", []).append(a["alias"])
                    ev(f"QUEUE_CANCEL {job['id']} {a['alias']} cpu after {waited / 60:.0f} min -> account cooled 2 h")
                else:
                    ev(f"QUEUE_CANCEL {job['id']} {a['alias']} rtx after {waited / 60:.0f} min (#{s['queue_cancels'][a['alias']]})")
                    if s["queue_cancels"][a["alias"]] >= 5:
                        s.setdefault("avoid", []).append(a["alias"])
                        ev(f"MOVE-ACC {job['id']} away from {a['alias']}")
    elif stt in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
        download(job, a, s, stt, accs)
        h[f"proven_{kind}"] = h.get(f"proven_{kind}") or s.get("started_at") is not None or stt == "COMPLETE"
    else:
        s["unknown"] = s.get("unknown", 0) + 1               # never destructive on unknown (HMM-OPS-47)


def anonymize(dest, accs):
    users = [(a["user"], a["alias"]) for a in accs if a["user"]]
    for f in glob.glob(os.path.join(dest, "**", "*"), recursive=True):
        if os.path.isfile(f) and os.path.getsize(f) < 50e6 and f.endswith((".log", ".json", ".txt", ".csv", ".md", ".xml", ".html")):
            t = open(f, errors="ignore").read()
            t2 = t
            for u, al in users:
                t2 = re.sub(re.escape(u), al, t2, flags=re.I)
            if t2 != t:
                open(f, "w").write(t2)


def download(job, a, s, stt, accs):
    dest = os.path.join(ROOT, job["results_dir"], job["id"])
    os.makedirs(dest, exist_ok=True)
    rc, out = 1, ""
    for _ in range(3):
        rc, out = kg(a["token"], "kernels", "output", f"{s['owner']}/{s['slug']}", "-p", dest, "-o", timeout=1200)
        if rc == 0:
            break
    anonymize(dest, accs)
    log = ""
    for f in glob.glob(os.path.join(dest, "*.log")):
        try:
            raw = open(f, errors="ignore").read()
            try:                                     # Kaggle script logs are a JSON list of stream chunks
                raw = "".join(x.get("data", "") for x in json.loads(raw))
                open(f, "w").write(raw)
            except (ValueError, AttributeError, TypeError):
                pass
            log += raw
        except OSError:
            pass
        if os.path.basename(f) != "kaggle.log":                 # stable log name in the repo
            os.replace(f, os.path.join(dest, "kaggle.log"))
    s["finished_at"] = now()
    s["kaggle_state"] = stt
    gate_f = os.path.join(dest, "out", "gate.json")
    if os.path.exists(os.path.join(dest, "out", "meta.json")) and os.path.exists(gate_f):
        g = json.load(open(gate_f))
        s["status"] = g.get("status", "FAIL")
        s["decision"] = str(g.get("decision", ""))[:300]
        try:
            s["elapsed_s"] = json.load(open(os.path.join(dest, "out", "meta.json"))).get("elapsed_s")
        except ValueError:
            pass
    elif "KQ_NO_GPU" in log:
        s["status"] = "TODO"
        s["infra"] = s.get("infra", 0) + 1
    elif "JOB_FAILED" in log or "Traceback" in log or os.path.exists(os.path.join(dest, "out", "error.json")):
        s["status"] = "CODE_FAIL"
        tail = [l for l in log.splitlines() if l.strip() and "NbConvert" not in l and "Warning" not in l][-4:]
        s["reason"] = " | ".join(tail)[-400:]
    else:
        s["infra"] = s.get("infra", 0) + 1
        s["status"] = "TODO" if s["infra"] < MAX_INFRA else "INFRA_FAIL"
        s["reason"] = f"no output (kaggle {stt}, download rc={rc}: {out.strip()[-160:]})"
    ev(f"{s['status']} {job['id']} ({stt}, {s.get('elapsed_s', '?')}s) -> {os.path.relpath(dest, ROOT)}"
       + (f" :: {s.get('reason', '')[-200:]}" if s["status"] not in TERMINAL else f" :: {s.get('decision', '')[:160]}"))
    s["_new"] = True


# ---------------------------------------------------------------- slot sync with Kaggle (QL-A59)
def sync(accs, st, health):
    ours = {(s.get("owner"), s.get("slug")) for jid, s in st.items() if not jid.startswith("_") and s.get("status") in ACTIVE}
    ext = {}
    for a in accs:
        rc, out = kg(a["token"], "kernels", "list", "--mine", "--page-size", "40", "--csv", "--sort-by", "dateRun")
        cnt = {"cpu": 0, "gpu": 0}
        if rc != 0:
            ext[a["user"]] = cnt
            continue
        for line in out.splitlines()[1:]:
            parts = line.split(",")
            if len(parts) < 4 or "/" not in parts[0]:
                continue
            ref = parts[0]
            try:
                ts = calendar.timegm(time.strptime(parts[3].strip()[:19], "%Y-%m-%d %H:%M:%S"))
            except ValueError:
                continue
            if now() - ts > 13 * 3600:
                continue
            owner, sl = ref.split("/", 1)
            if (owner, sl) in ours:
                continue
            rc2, o2 = kg(a["token"], "kernels", "status", ref)
            if parse_status(o2) in ("RUNNING", "QUEUED"):
                shutil.rmtree(os.path.join(WORK, "pullmeta"), ignore_errors=True)
                rc3, o3 = kg(a["token"], "kernels", "pull", ref, "-m", "-p", os.path.join(WORK, "pullmeta"))
                k = "cpu"
                try:
                    m = json.load(open(os.path.join(WORK, "pullmeta", "kernel-metadata.json")))
                    k = "gpu" if m.get("enable_gpu") else "cpu"
                except (OSError, ValueError):
                    k = "gpu"                               # unknown -> assume the scarcer resource is taken
                cnt[k] += 1
        ext[a["user"]] = cnt
        if cnt["cpu"] or cnt["gpu"]:
            ev(f"SYNC {a['alias']}: external in-flight cpu={cnt['cpu']} gpu={cnt['gpu']}")
    st["_external"] = ext
    st["_synced_at"] = now()


# ---------------------------------------------------------------- git (QL-A57)
def git_commit(accs, msg):
    if os.environ.get("ML_NO_GIT"):
        return
    users = [a["user"] for a in accs if a["user"]]
    toks = [a["token"] for a in accs]
    run = lambda *c: subprocess.run(["git", "-C", ROOT, *c], capture_output=True, text=True, timeout=300)
    run("add", *glob.glob(os.path.join(ROOT, "research", "*", "results")), "ops/state_anon.json")   # results only
    diff = run("diff", "--cached").stdout
    leak = [u for u in users if re.search(re.escape(u), diff, re.I)] + [t[-6:] for t in toks if t in diff]
    if leak:
        run("reset", "-q")
        ev(f"GIT_BLOCKED: staged diff contains {len(leak)} account identifiers; anonymise first (QL-A55)")
        return
    if not diff.strip():
        return
    r = run("commit", "-q", "-m", msg)
    if r.returncode != 0:
        ev(f"GIT commit failed: {r.stderr[-200:]}")
        return
    br = run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    for k in range(4):
        r = run("push", "-q", "-u", "origin", br)
        if r.returncode == 0:
            return
        if "rejected" in r.stderr or "fetch first" in r.stderr:
            run("fetch", "-q", "origin", br)
            run("merge", "--no-edit", "-q", "FETCH_HEAD")
        time.sleep(2 ** (k + 1))
    ev(f"GIT push failed: {r.stderr[-200:]}")


# ---------------------------------------------------------------- main loop
def cycle(accs, st, health):
    plan = load_plans()
    byid = {j["id"]: j for j in plan}
    for jid, s in list(st.items()):
        if not jid.startswith("_") and s.get("status") in ACTIVE and jid in byid:
            poll(byid[jid], accs, st, health)
    for j in plan:                                    # CODE_FAIL re-armed when its code changed (fix released)
        s = st.get(j["id"])
        if s and s.get("status") in ("CODE_FAIL", "INFRA_FAIL") and s.get("bundle_hash") != code_hash(j):
            ev(f"REARM {j['id']} (code changed since {s['status']})")
            s.update(status="TODO", infra=0)
    for j in sorted(plan, key=lambda j: (j.get("wave", 1), j.get("prio", 5), -j.get("est_min", 0))):
        s = st.get(j["id"], {})
        if s.get("status", "TODO") != "TODO" or j.get("hold"):
            continue
        d = dep_state(j, st)
        if d == "ok":
            push(j, accs, st, health)
        elif isinstance(d, tuple):
            st[j["id"]] = dict(s, status="SKIPPED", reason=d[1], track=j.get("track"), wave=j.get("wave"))
            ev(f"SKIPPED {j['id']}: {d[1]}")
            st[j["id"]]["_new"] = True
    new = [jid for jid, s in st.items() if not jid.startswith("_") and s.pop("_new", False)]
    save_state(st, accs)
    health_save(health)
    if new:
        summ = ", ".join(f"{j}={st[j]['status']}" for j in new)
        git_commit(accs, f"results: {summ}"[:200])
    return plan


def finished(plan, st):
    return all(st.get(j["id"], {}).get("status") in TERMINAL + ("CODE_FAIL", "INFRA_FAIL") for j in plan)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    os.makedirs(WORK, exist_ok=True)
    if cmd in ("loop", "once"):
        lockf = open(os.path.join(WORK, "kq.lock"), "w")
        try:
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)            # HMM-OPS-39
        except OSError:
            sys.exit("another kq loop is running")
    accs = accounts()
    st = load_state()
    health = health_load()
    if cmd == "users":
        for a in accs:
            print(a["alias"], "ok")
    elif cmd == "status":
        for jid, s in sorted(st.items()):
            if not jid.startswith("_"):
                print(f"{jid:16s} {s.get('status'):10s} {next((a['alias'] for a in accs if a['user'] == s.get('owner')), '-'):4s} "
                      f"{s.get('decision', s.get('reason', ''))[:110]}")
    elif cmd == "sync":
        sync(accs, st, health)
        save_state(st, accs)
    elif cmd in ("once", "loop"):
        ev(f"START accounts={len(accs)} ({' '.join(a['alias'] for a in accs)})")
        if now() - st.get("_synced_at", 0) > 600:
            sync(accs, st, health)
        while True:
            plan = cycle(accs, st, health)
            if cmd == "once":
                break
            if plan and finished(plan, st) and not os.environ.get("ML_KEEP_ALIVE"):
                ev("LOOP all planned jobs terminal")
                break
            if now() - st.get("_synced_at", 0) > 1800:            # external sessions end: re-sync every 30 min
                sync(accs, st, health)
            time.sleep(POLL)


if __name__ == "__main__":
    main()
