"""Launcher policy tests against ops/mock_kaggle.py (no network). Run: python3 ops/test_kq.py -> 'KQ TESTS OK'"""
import os, sys, json, tempfile, importlib, shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def setup(scenario, plans, ntok=2):
    root = tempfile.mkdtemp()
    work = os.path.join(root, "_work")
    mock = os.path.join(root, "_mock")
    os.makedirs(mock)
    os.makedirs(os.path.join(root, "research", "shared"))
    open(os.path.join(root, "research", "shared", "jobio.py"), "w").write("X = 1\n")
    for trk, jobs in plans.items():
        os.makedirs(os.path.join(root, "research", trk, "code"))
        open(os.path.join(root, "research", trk, "code", "run.py"), "w").write("print('hi')\n")
        json.dump(jobs, open(os.path.join(root, "research", trk, "plan_w1.json"), "w"))
    toks = [f"TOKEN{i}" for i in range(ntok)]
    scenario.setdefault("users", {t: f"realuser{i}" for i, t in enumerate(toks)})
    json.dump(scenario, open(os.path.join(mock, "scenario.json"), "w"))
    os.environ.update(ML_ROOT=root, ML_WORK=work, MOCK_DIR=mock, ML_ACC=" ".join(toks), ML_NO_GIT="1",
                      ML_API_GAP="0", ML_KAGGLE=os.path.join(HERE, "mock_kaggle.py"))
    sys.path.insert(0, HERE)
    import kq
    importlib.reload(kq)
    kq.time.sleep = lambda s: None
    return kq, root, mock


def job(trk, jid, deps=(), wave=1):
    return {"id": f"{trk}-{jid}", "track": trk, "job": jid, "wave": wave, "kind": "cpu",
            "entry": f"research/{trk}/code/run.py", "code_dirs": [f"research/{trk}/code"], "cfg": {"job": jid},
            "deps": list(deps), "est_min": 1, "results_dir": f"research/{trk}/results"}


def calls(mock):
    return json.load(open(os.path.join(mock, "calls.json")))


def run_cycles(kq, n):
    accs = kq.accounts(); st = kq.load_state(); h = kq.health_load()
    for _ in range(n):
        kq.cycle(accs, st, h)
    return accs, st, h


# 1. dependency chain: PASS unlocks child, FAIL skips child; 429 does not fail anything; anonymised outputs
kq, root, mock = setup({"rate_limit_once": True, "jobs": {"ml-t-b": {"outcome": "FAIL"}}},
                       {"t": [job("t", "A"), job("t", "B"), job("t", "C", ["t-A"]), job("t", "D", ["t-B"]),
                              job("t", "E", ["t-A", "t-C"], wave=2)]})
accs, st, h = run_cycles(kq, 6)
assert st["t-A"]["status"] == "PASS", st["t-A"]
assert st["t-B"]["status"] == "FAIL"
assert st["t-C"]["status"] == "PASS" and st["t-E"]["status"] == "PASS", st
assert st["t-D"]["status"] == "SKIPPED" and "t-B" in st["t-D"]["reason"]
g = open(os.path.join(root, "research/t/results/t-A/out/gate.json")).read()
assert "realuser" not in g and "k01" in g, g
assert os.path.exists(os.path.join(root, "research/t/results/t-A/kaggle.log"))
anon = open(os.path.join(root, "ops/state_anon.json")).read()
assert "realuser" not in anon and "TOKEN" not in anon
assert not any("TOKEN" in open(os.path.join(dp, f), errors="ignore").read()
               for dp, _, fs in os.walk(os.path.join(root, "research")) for f in fs)
shutil.rmtree(root)

# 2. QR-A01: unproven account gets 1 in-flight job; once proven, fills 5 CPU before using account 2 (T7)
jobs = [job("t", f"J{i}") for i in range(8)]
kq, root, mock = setup({"jobs": {f"ml-t-j{i}": {"statuses": ["RUNNING"] * 50} for i in range(8)}}, {"t": jobs})
accs, st, h = run_cycles(kq, 1)
own = [s["owner"] for s in st.values() if isinstance(s, dict) and s.get("status") in kq.ACTIVE]
assert own.count("realuser0") == 1 and own.count("realuser1") == 1, own      # one probe job per unproven account
accs, st, h = run_cycles(kq, 2)
own = [s["owner"] for s in st.values() if isinstance(s, dict) and s.get("status") in kq.ACTIVE]
assert own.count("realuser0") == 5 and own.count("realuser1") == 3, own
shutil.rmtree(root)

# 3. CPU job QUEUED too long -> cancelled (only when QUEUED), account cooled, job re-routed elsewhere
kq, root, mock = setup({"jobs": {"ml-t-q": {"statuses": ["QUEUED"] * 3 + ["RUNNING"] * 3 + ["COMPLETE"]}}},
                       {"t": [job("t", "Q")]})
accs, st, h = run_cycles(kq, 1)
first = st["t-Q"]["owner"]
st["t-Q"]["pushed_at"] -= 3600
kq.cycle(accs, st, h)
assert st["t-Q"]["status"] in kq.ACTIVE and st["t-Q"]["owner"] != first, st["t-Q"]
assert any(c[1:3] == ["kernels", "delete"] for c in calls(mock))
assert h["k01"]["cool_cpu"] > kq.now()
shutil.rmtree(root)

# 4. CODE_FAIL stops (no blind re-push) and is re-armed when the code changes
kq, root, mock = setup({"jobs": {"ml-t-x": {"outcome": "CODE"}}}, {"t": [job("t", "X")]})
accs, st, h = run_cycles(kq, 4)
assert st["t-X"]["status"] == "CODE_FAIL" and st["t-X"]["tries"] == 1 and "boom" in st["t-X"]["reason"]
open(os.path.join(root, "research/t/code/run.py"), "a").write("# fix\n")
kq.cycle(accs, st, h)
assert st["t-X"]["status"] in kq.ACTIVE and st["t-X"]["tries"] == 2
shutil.rmtree(root)

# 5. "Maximum session" PUSHFAIL is not a try: account cooled, job goes to the next account
kq, root, mock = setup({"max_session": ["realuser0"]}, {"t": [job("t", "M")]})
accs, st, h = run_cycles(kq, 1)
assert st["t-M"]["owner"] == "realuser1" and st["t-M"]["tries"] == 1, st["t-M"]
assert h["k01"]["cool_cpu"] > kq.now()
shutil.rmtree(root)

# 6. a plan added while the loop runs is picked up on the next cycle (wave-2 push without waiting)
kq, root, mock = setup({}, {"t": [job("t", "A")]})
accs, st, h = run_cycles(kq, 2)
assert st["t-A"]["status"] == "PASS", (st["t-A"], calls(mock))
json.dump([job("t", "B1", ["t-A"], wave=2)], open(os.path.join(root, "research/t/plan_w2.json"), "w"))
kq.cycle(accs, st, h)
assert st["t-B1"]["status"] in kq.ACTIVE
# script built from the bundle compiles, carries dep outputs, gpu/internet invariants hold
d = os.path.join(os.environ["ML_WORK"], "kernels", "t-B1")
m = json.load(open(os.path.join(d, "kernel-metadata.json")))
assert m["enable_internet"] and not m["enable_gpu"] and m["competition_sources"] == []
gm = kq.meta_for(job("t", "G"), "u", "rtx")
assert gm["machine_shape"] == "NvidiaRtxPro6000" and not gm["enable_internet"] and gm["competition_sources"] == ["generalist-gaming-agent"]
import base64, io, tarfile
src = open(os.path.join(d, "script.py")).read()
b = eval(src.split("\n", 1)[0].split("=", 1)[1])
names = tarfile.open(fileobj=io.BytesIO(base64.b64decode(b)), mode="r:gz").getnames()
assert "research/t/results/t-A/out/gate.json" in names and "research/shared/jobio.py" in names, names
shutil.rmtree(root)
# 7. deps_terminal: runs once the dep is terminal even if it FAILed
kq, root, mock = setup({"jobs": {"ml-t-f": {"outcome": "FAIL"}}}, {"t": [job("t", "F"), dict(job("t", "S"), deps_terminal=["t-F"])]})
accs, st, h = run_cycles(kq, 4)
assert st["t-F"]["status"] == "FAIL" and st["t-S"]["status"] == "PASS", st
shutil.rmtree(root)
print("KQ TESTS OK")
