#!/usr/bin/env python3
"""Fake `kaggle` CLI for ops/test_kq.py (QL-A15: launcher changes run against a mock before going live).
State dir: $MOCK_DIR. Scenario: $MOCK_DIR/scenario.json
  {"users": {"<token>": "<user>"},
   "jobs": {"<slug>": {"statuses": ["QUEUED", "RUNNING", "COMPLETE"], "outcome": "PASS|FAIL|BLOCKED|CODE|NONE"}},
   "max_session": ["<user>"], "rate_limit_once": true}"""
import os, sys, json

D = os.environ["MOCK_DIR"]
sc = json.load(open(os.path.join(D, "scenario.json")))
calls_f = os.path.join(D, "calls.json")
calls = json.load(open(calls_f)) if os.path.exists(calls_f) else []
tok = os.environ.get("KAGGLE_API_TOKEN", "")
user = sc["users"].get(tok, "nobody")
a = sys.argv[1:]
calls.append([user] + a)
json.dump(calls, open(calls_f, "w"))
if sc.get("rate_limit_once") and not os.path.exists(os.path.join(D, "rl_done")):
    open(os.path.join(D, "rl_done"), "w").write("1")
    print("429 Client Error: Too Many Requests"); sys.exit(1)
cnt_f = os.path.join(D, "cnt.json")
cnt = json.load(open(cnt_f)) if os.path.exists(cnt_f) else {}


def save():
    json.dump(cnt, open(cnt_f, "w"))


if a[:2] == ["config", "view"]:
    print(f"- username: {user}")
elif a[:2] == ["kernels", "push"]:
    meta = json.load(open(os.path.join(a[3], "kernel-metadata.json")))
    if user in sc.get("max_session", []):
        print("Maximum batch CPU session count of 5 reached"); sys.exit(1)
    sl = meta["id"].split("/")[1]
    cnt["push:" + sl] = cnt.get("push:" + sl, 0) + 1
    cnt["owner:" + sl] = user
    cnt["st:" + sl] = 0
    save()
    compile(open(os.path.join(a[3], "script.py")).read(), "s", "exec")
    print(f"Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/{meta['id']}")
elif a[:2] == ["kernels", "status"]:
    sl = a[2].split("/")[1]
    seq = sc.get("jobs", {}).get(sl, {}).get("statuses", ["COMPLETE"])
    i = cnt.get("st:" + sl, 0)
    cnt["st:" + sl] = i + 1
    save()
    print(f'{a[2]} has status "KernelWorkerStatus.{seq[min(i, len(seq) - 1)]}"')
elif a[:2] == ["kernels", "output"]:
    sl = a[2].split("/")[1]
    dest = a[4]
    oc = sc.get("jobs", {}).get(sl, {}).get("outcome", "PASS")
    os.makedirs(os.path.join(dest, "out"), exist_ok=True)
    log = f"KQ_START by {user}\n"
    if oc in ("PASS", "FAIL", "BLOCKED"):
        json.dump({"status": oc, "decision": f"mock {oc} run by {user}"}, open(os.path.join(dest, "out", "gate.json"), "w"))
        json.dump({"elapsed_s": 1.5}, open(os.path.join(dest, "out", "meta.json"), "w"))
        log += "JOB_DONE\n"
    elif oc == "CODE":
        log += "Traceback (most recent call last):\nValueError: boom\nJOB_FAILED\n"
    open(os.path.join(dest, sl + ".log"), "w").write(log)
elif a[:2] == ["kernels", "delete"]:
    cnt["deleted:" + a[2].split("/")[1]] = True
    save()
    print("deleted")
elif a[:2] == ["kernels", "list"]:
    print("ref,title,author,lastRunTime,totalVotes")
else:
    print("unknown", a); sys.exit(2)
