# G0 — GCMR targeted baseline and metric audit (Wave 0)

**Status:** COMPLETED · **Gate:** CONDITIONAL PASS (narrow) — the Brier-superiority claim is dropped; only the
certified-no-harm property survives and goes to G1 as a diagnostic.

## Commands
```bash
cd legacy && python3 pilot.py            # unmodified V3.1 pilot, rerun in a copy (archive untouched)
cd .. && python3 G0_audit.py --out results
```
CPU only; G0_audit.py runs in ~15 s (4 vCPU). Seeds: original 0..11 and 100 untouched seeds 1000..1099
(each offset +3400 as in the legacy code). Raw per-seed outputs: `results/G0_raw_*.csv`.

## 1. Reproducibility of the V3.1 pilot
Rerun vs archived `pilot_results.csv`: source, naive_bayes, max_entropy_brier and GCMR agree to ≤ 8e-15.
`one_view` differs (max 0.05 Brier in one seed): its SLSQP solve depends on the SciPy version
(archive 1.17.0, here 1.18.1); the archived single `one_view` solver failure does not recur.
Pinned versions belong in any future GCMR job.

## 2. Brier metric
The legacy risk `w·p² + q·(1−2p)` equals the direct count-based Brier `Σ[n₁(1−p)² + n₀p²]/N`; this is asserted
in code for all 2,240+ method-runs. **The metric is correct.** Caveat: evaluation is transductive — the same target
sample supplies unlabeled X for the repair and labels for scoring (labels are never used in fitting).

## 3. What `max_entropy_brier` actually is
It calls the same `repair` with reference 0.5, i.e. it minimises Σ w(p−½)² over GCMR's own feasible set. That
maximises the expected Brier entropy Σ w·p(1−p), which is the **Grünwald–Dawid (2004) robust-Bayes / minimax
predictor for Brier loss** over that set. Numerically confirmed: worst-case Brier over the feasible set
(LP, `worst_case_brier`) is ≈0.20 for max-entropy vs ≈0.34 for GCMR and ≈0.37 for source in every shifted
scenario. **On its own robustness criterion GCMR is dominated by this baseline.** The name is accurate but
it should be described as the minimax-Brier baseline in any write-up.

## 4. Why Naive Bayes wins under coupling shift
The simulator draws per-class marginals N, P and prior 0.5 fixed; only the X1–X2 coupling inside each class
changes. Class-conditional marginals + prior are exactly NB's sufficient statistics, so NB is invariant to this
shift by construction. It loses badly in iid (100/100 runs harmed) because the coupling is 85% non-independent.

## 5. Label-shift baselines (BBSE, EM/Saerens)
The target prior is 0.5 in **every** scenario (measured 0.4998–0.5006), so no scenario satisfies or exercises the
label-shift assumption. BBSE/EM estimate π ≈ 0.505–0.511 and therefore behave like noisy copies of source
(harm in 50–73% of runs, mean ≈ source). Conclusion: label-shift baselines are not the relevant comparator for these
scenarios; a genuine prior-shift scenario is needed (planned in G1).

## 6. Results — 100 untouched seeds (`results/G0_summary_ext100.csv`), mean Brier [95% CI], harmed runs
| scenario | source | GCMR | naive_bayes | max_entropy | BBSE | cell oracle (ref.) |
|---|---|---|---|---|---|---|
| iid | 0.076 | 0.076 (0 harmed) | 0.139 (100) | 0.150 (100) | 0.076 (58 tiny) | 0.076 |
| coupling_shift | 0.195 | **0.170** [0.160, 0.179] (0) | **0.141** [0.137, 0.146] (21) | 0.153 [0.149, 0.156] (28) | 0.203 (71) | 0.079 |
| mild_moment_shift | 0.238 | 0.214 [0.207, 0.222] (0) | 0.187 (12) | **0.182** (13) | 0.245 (73) | 0.141 |
| label_flip (assumption violated) | 0.622 | 0.618 (25 harmed) | 0.596 (38) | **0.445** (1) | 0.624 (51) | 0.079 |

Paired differences GCMR − baseline (`results/G0_head_to_head_ext100.csv`): GCMR beats source by 0.026
[0.020, 0.031] (coupling) and 0.023 [0.019, 0.028] (mild); it **loses** to NB by 0.028 [0.019, 0.037] and to
max-entropy by 0.017 [0.008, 0.026] under coupling shift, and by 0.027 / 0.032 under mild shift. The 12-seed
pilot conclusions all reproduce on 100 fresh seeds.

## 7. Is the certificate a distinct guarantee? (decisive check)
GCMR's certificate = worst-case Brier improvement over source across the feasible set; on every run whose true
labels are feasible, realised gain ≥ certificate (0 violations / 296 feasible runs). We wrapped the same certificate
around NB and max-entropy (deploy only if their certificate > 0): **their certificate was never positive**
(0/400 deployments), so "certified NB/max-entropy" collapse to source. GCMR deploys in 90/100 runs with
certificate ≈ 0.008 and realised gain ≈ 0.025. So the certified-no-harm improvement is specific to GCMR's
projection — this is the only property that distinguishes it from simple baselines.

## 8. Failure under violated assumptions
In label_flip the true labels violate the moment constraints in 100/100 runs, yet GCMR still deploys
(90/100) and harms 25/100. The certificate cannot detect the violation from unlabeled X alone.

## Gate decision
Gate: "Do not continue if GCMR cannot outperform **or** offer a distinct guarantee against simple baselines."
- Outperform: **NO** — NB and max-entropy are better in mean Brier under shift; max-entropy is better in worst case.
- Distinct guarantee: **YES, narrow** — certified no-harm improvement over a given source predictor when the
  moment-invariance assumption holds; simple baselines wrapped in the same certificate never certify.

⇒ CONDITIONAL PASS to G1 (3 CPUh, diagnostic only). G1 must: include certified variants and the minimax baseline,
add a true prior-shift scenario and a no-shift negative control, test oracle vs misspecified graph, and test an
assumption-violation detector. Any GCMR claim is restricted to "certified safe improvement", never "better Brier
than simple baselines".
