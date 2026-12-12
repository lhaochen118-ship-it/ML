"""GCMR K7-final: final claim ledger with GO/NO-GO, once K4/K5/K6 are terminal (PASS/FAIL/BLOCKED/SKIPPED).

Plan deps: gcmr-K0, gcmr-K2, gcmr-K3 (PASS) + deps_terminal gcmr-K4, gcmr-K5, gcmr-K6 (any terminal state). Outputs of a
skipped/blocked job may be absent: every read is defensive and the branch is recorded as such. The K7-theory checks are
re-run here (deterministic, < 1 min) so the ledger does not depend on the K7-theory job being bundled.
Gate (registry K7): reviewer-grade contribution matrix; if the graph-budgeted rule is not different from prior art or
does not create its own benefit -> NO-GO paper method, negative/discovery report. Status PASS only for a GO with every
required branch PASS; otherwise FAIL (a negative decision note, never a false PASS). No acceptance claim.
"""
import sys, json, shutil, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent.parent / "shared"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import jobio  # noqa: E402

JOBS = ["gcmr-K0", "gcmr-K2", "gcmr-K3", "gcmr-K4", "gcmr-K5", "gcmr-K6"]


def read_job(cfg, jid):
    d = (cfg.get("deps_out") or {}).get(jid)
    rec = {"id": jid, "dir_present": bool(d and Path(d).is_dir()), "status": None, "gate": None}
    if not rec["dir_present"]:
        rec["status"] = "SKIPPED_OR_NOT_RUN (no outputs bundled)"
        return rec
    gp, ep = Path(d) / "gate.json", Path(d) / "error.json"
    if gp.exists():
        g = json.loads(gp.read_text())
        rec.update(status=g.get("status"), gate=g)
    elif ep.exists():
        rec["status"] = "CODE_FAIL (error.json, no gate)"
    else:
        rec["status"] = "SKIPPED_OR_NOT_RUN (no gate.json)"
    rec["dir"] = d
    return rec


def ev(rec, *path, default=None):
    x = rec.get("gate") or {}
    for p in path:
        if not isinstance(x, dict) or p not in x:
            return default
        x = x[p]
    return x


def fmt(x, nd=5):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def main(cfg, out):
    out = Path(out)
    smoke = bool(cfg.get("smoke"))
    J = {j: read_job(cfg, j) for j in JOBS}
    st = {j: J[j]["status"] for j in JOBS}
    jobio.stage("theory checks (re-run)")
    import k7_theory
    checks, cx = k7_theory.run_checks(smoke=smoke, deps_out=cfg.get("deps_out"))
    theory_ok = all(v["ok"] for v in checks.values())
    shutil.copy2(HERE / "theory_notes.md", out / "theory_notes.md")
    jobio.dump(str(out / "theory_checks.json"), checks)
    P = lambda j: st[j] == "PASS"  # noqa: E731
    # --------------------------------------------------------------- evidence pulled from the gates
    k2m = ev(J["gcmr-K2"], "evidence", "pooled_medians", default={}) or {}
    k2g = ev(J["gcmr-K2"], "evidence", "gate_selection", default={}) or {}
    k3e = ev(J["gcmr-K3"], "evidence", default={}) or {}
    vb = k3e.get("valid_shift_mean_brier", {})
    k4sel = ev(J["gcmr-K4"], "evidence", "selection_real_H05_H06", default=None)
    k4per = ev(J["gcmr-K4"], "evidence", "per_dataset", default=None)
    k6ci = ev(J["gcmr-K6"], "evidence", "cis", default=None)
    k5e = ev(J["gcmr-K5"], "evidence", default=None)
    real_sel_ok = bool(k4sel and k4sel.get("pooled"))
    # --------------------------------------------------------------- decisions
    go_paper = all([P("gcmr-K0"), P("gcmr-K2"), theory_ok, P("gcmr-K4"), real_sel_ok, P("gcmr-K6")])
    decisions = {
        "paper_method_graph_aware_selection": "GO (conditional: K2 passed only via the 0.0005 tolerance)" if go_paper
        else "NO-GO",
        "practical_controlled_shift_claim": "GO" if P("gcmr-K4") else "NO-GO (K4 not PASS)",
        "generalization_locked_confirmation": "GO" if (P("gcmr-K4") and P("gcmr-K6")) else "NO-GO (K4/K6 not both PASS)",
        "natural_shift_claim": "GO" if P("gcmr-K5") else "NO-GO: claims limited to controlled shift (K5 not PASS)",
        "theory_as_contribution": "NO-GO as standalone contribution: T1/T3/T4/T5 are known or standard facts "
                                  "(contribution matrix)",
        "acceptance_claim": "never claimed"}
    reasons = []
    for j, need in (("gcmr-K0", "no prior-art equivalence"), ("gcmr-K2", "synthetic graph benefit"),
                    ("gcmr-K4", "real controlled-shift benefit"), ("gcmr-K6", "locked confirmation")):
        if not P(j):
            reasons.append(f"{j} = {st[j]} ({need} not established)")
    if not theory_ok:
        reasons.append("a theory check failed")
    if P("gcmr-K4") and not real_sel_ok:
        reasons.append("K4: graph-aware selection does not meet the K2 rule on real data (H06 not supported)")
    skipped = {j: st[j] for j in ("gcmr-K4", "gcmr-K5", "gcmr-K6") if st[j] != "PASS"}
    # --------------------------------------------------------------- hypotheses
    H = {
        "H01": "supported: proved (T1) + no violation in K1 (implied PASS: K2/K3 depend on it), K2-K6 and C1",
        "H02": f"supported under IID: K3 no violation on feasible labels (max {fmt(k3e.get('max_violation_feasible_labels'))}); "
               "C1 event-E rate reported in theory_checks.json",
        "H03": "supported: proved (T3); K2 and C2 bridge checks 0 failures" if theory_ok else "check failed",
        "H04": "supported with qualification: cycle ambiguity needs capacity slack (K2: 32 capacity-binding cases)",
        "H05": (f"synthetic: K2 width ratio vs fixed {fmt(k2g.get('vs_fixed', {}).get('width_ratio'), 3)}, vs random "
                f"{fmt(k2g.get('vs_random', {}).get('width_ratio'), 3)}; real: K4 rule "
                f"{k4sel if k4sel is not None else 'not available (K4 not run / failed)'}"),
        "H06": ("weak: K2 passed only via the pre-registered 0.0005 same-certificate tolerance (graph-aware median "
                f"certificate {fmt(k2m.get('graph_aware', {}).get('cert'))} vs max-cert-only "
                f"{fmt(k2m.get('max_cert_only', {}).get('cert'))}, all ~1e-3); real-data rule: "
                f"{(k4sel or {}).get('pooled', 'not available')}"),
        "H07": "not tested (backlog; no surrogate needed at 4x4)",
        "H08": f"synthetic supported (K3 PASS); real controlled shift: K4 = {st['gcmr-K4']}",
        "H09": "supported conditionally: K3 IID median degradation 0 at both n",
        "H10": f"supported (impossibility T4); K3 label flip: {k3e.get('label_flip_GCMR')}",
        "H11": f"partially: monotonicity proved; natural-shift budget audit K5 = {st['gcmr-K5']}",
        "H12": "partial: one-partition GCMR == post-hoc LLP proportion projection (C5, exact); risk-DRO == max-entropy "
               "!= GCMR; two-partition transported-moment setting not found in the works read (weak evidence)",
        "H13": f"K4 = {st['gcmr-K4']}, K6 = {st['gcmr-K6']}",
        "H14": f"K5 = {st['gcmr-K5']}",
        "H15": "GO (conditional)" if go_paper else "NO-GO (see reasons)"}
    caveats = [
        "K2 passed only via the pre-registered 0.0005 same-certificate tolerance: graph-aware median certificate "
        f"{fmt(k2m.get('graph_aware', {}).get('cert'))} vs max-certificate-only {fmt(k2m.get('max_cert_only', {}).get('cert'))}"
        " (all certificates on the ~1e-3 scale); its win is on width W, not certificate.",
        "K3: naive Bayes had clearly better raw Brier than GCMR under valid coupling shift "
        f"(NB {fmt(vb.get('naive_bayes@12000'), 3)} vs GCMR {fmt(vb.get('GCMR@12000'), 3)} at n=12000; "
        f"NB {fmt(vb.get('naive_bayes@1000'), 3)} vs GCMR {fmt(vb.get('GCMR@1000'), 3)} at n=1000). GCMR is a safe "
        "repair of a given anchor, not the best predictor.",
        "K3: GCMR median certificate was "
        f"{fmt((k3e.get('valid_shift_median_cert_GCMR') or {}).get('1000'))} at n=1000 (useful only at n=12000: "
        f"{fmt((k3e.get('valid_shift_median_cert_GCMR') or {}).get('12000'))}).",
        "All guarantees are transductive (observed target batch) and need IID sampling within domains; label flips are "
        "invisible from X_t (H10).",
        "Prior-art audit is partial (theory_notes.md, limitations): overlapping-bag LLP (Saket) and the "
        "statistical-matching literature were not read in full.",
        "Wave-1 gates are unchanged; nothing in this ledger re-tunes or re-gates them."]
    if k4per:
        caveats.append("K4 per dataset: " + "; ".join(
            f"{k}: envs with >=2% reduction {v.get('n_envs_rel_reduction_ok')}/3, median cert {fmt(v.get('median_cert'))},"
            f" CI {fmt(v.get('paired_ci_gain', {}).get('lo'))}..{fmt(v.get('paired_ci_gain', {}).get('hi'))}"
            for k, v in k4per.items()))
    if k6ci:
        caveats.append("K6 CIs: " + "; ".join(f"{k}: [{fmt(v.get('lo'))}, {fmt(v.get('hi'))}]" for k, v in k6ci.items()))
    if k5e:
        caveats.append(f"K5 ({k5e.get('dataset')}): budget d {fmt(k5e.get('budget_d'))}, audit supports A = "
                       f"{ev(J['gcmr-K5'], 'criteria', 'audit_supports_assumption')}, conditional gain CI "
                       f"{k5e.get('conditional_gain_ci')}")
    ledger = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job_status": st,
              "skipped_or_failed_branches": skipped, "decisions": decisions, "no_go_reasons": reasons,
              "hypotheses": H, "caveats": caveats, "theory_ok": theory_ok,
              "theory_counterexamples": {k: checks["C4_dominance"][k] for k in ("own_radius_cx", "realized_gain_cx",
                                                                                "empty_all_cx")},
              "decisions_from": {j: ev(J[j], "decision") for j in JOBS}}
    jobio.dump(str(out / "final_claim_ledger.json"), ledger)
    md = ["# GCMR final claim ledger (K7-final)", "",
          f"Generated {ledger['created_utc']}. Research ledger, not a publication or acceptance claim.", "",
          "## Job outcomes", "", "| Job | Status | Decision |", "|---|---|---|"]
    md += [f"| {j} | {st[j]} | {str(ev(J[j], 'decision') or '-')[:220]} |" for j in JOBS]
    md += [f"| gcmr-K7-theory (re-run here) | {'PASS' if theory_ok else 'FAIL'} | numerical checks of theory_notes.md |",
           "", "Skipped / failed / blocked branches: " + (json.dumps(skipped) if skipped else "none"), "",
           "## GO / NO-GO", ""]
    md += [f"- **{k}**: {v}" for k, v in decisions.items()]
    if reasons:
        md += ["", "NO-GO reasons:"] + [f"- {r}" for r in reasons]
    md += ["", "## Hypotheses", "", "| H | Verdict |", "|---|---|"] + [f"| {k} | {v} |" for k, v in H.items()]
    md += ["", "## Honest caveats", ""] + [f"- {c}" for c in caveats]
    md += ["", "## Contribution matrix", "", "See theory_notes.md §T7 (shipped alongside). Paper-level novelty rests only "
           "on graph-aware budgeted witness selection (H06); everything else is known or standard."]
    (out / "final_claim_ledger.md").write_text("\n".join(md) + "\n")
    passed = go_paper
    dec = ("K7-final PASS: GO (conditional) for the graph-aware method; see ledger caveats." if passed else
           "K7-final FAIL = NO-GO paper method; negative/discovery ledger delivered (final_claim_ledger.md). "
           + ("; ".join(reasons) if reasons else ""))
    if smoke:
        dec = "SMOKE run: not a real gate. " + dec
    return {"status": "PASS" if passed else "FAIL",
            "criteria": {"theory_checks_ok": theory_ok, "k0_pass": P("gcmr-K0"), "k2_pass": P("gcmr-K2"),
                         "k4_pass": P("gcmr-K4"), "k4_real_selection_rule": real_sel_ok, "k6_pass": P("gcmr-K6"),
                         "k5_status": st["gcmr-K5"]},
            "evidence": {"job_status": st, "decisions": decisions, "no_go_reasons": reasons},
            "decision": dec}


if __name__ == "__main__":
    jobio.run(main)
