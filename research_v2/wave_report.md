# Wave 0 report — ML NeurIPS Research V2.0

Date: 2026-12-13 · Compute: one cloud container (4 vCPU, 15 GB RAM, no GPU) · Kaggle jobs run: 0 · GPU hours used: 0.
Exact commands: `reproducibility/commands.sh`. Environment: `reproducibility/environment.txt` and `requirements_lock.txt`.
Package checksums: `reproducibility/package_V2.0_sha256.txt`.
The V3.1 archive, the V1.0 PDF and the packaged V2.0 CSVs were left unmodified.

## Questions and outcomes
| Job | Question | Status | Gate decision | Key evidence |
|---|---|---|---|---|
| D0 | Is the direct structural interaction estimand distinct, identifiable, and not a restatement? | COMPLETED | **CONTINUE, narrowed scope** | Identifiable under A1–A4. Not new as an estimand: it is the CDE-level "mechanism interaction" (VanderWeele 2014; Berzuini–Dawid 2016; Plečko 2024). No prior work found on graph-aware, pair-level FDR for direct vs transitive interactions; Diamond names this an open problem. |
| D1 | Does the structural test separate direct from transitive interaction in a known-mediator SCM? | COMPLETED | **PASS (toy only)** | Rerun at n=1200 with 500 reps: reduced-form transitive rejection 100%; structural transitive 5.2% / 4.8%; direct power 100%; null p-values uniform (KS p = 0.39 and 0.64). |
| L0 | Does LQSA differ from active model selection, PPAT and OAT? | COMPLETED | **NO_GO** → L1–L3 skipped | It reduces to fixed-confidence (transductive) best-arm identification (Garivier–Kaufmann 2016; Fiez et al. 2019). PORTAL (arXiv 2610.37658, Oct 2026) already combines TTA, keeping the source model as incumbent, decision-value queries and a GK-type lower bound. |
| M0 | Is the Gamma MNAR LP more than a generic re-expression? | COMPLETED | **Conditional**: M1 exact toy only | The single-outcome Gamma LP is the marginal sensitivity model, which has a closed form. Weak-shadow LP with pretrained predictions is already R10. A narrow gap remains: joint multivariate MNAR with a deployment mask-policy shift and decision risk. Kill criteria are fixed in advance. |
| P0 | Does a risk-optimised low-rank PSD metric differ from RFM/AGOP/xRFM? | COMPLETED | **NO_GO** → P1–P2 skipped | MLKR (AISTATS 2007) is the method. Dai et al. (Stat. Sinica 2022) is its statistical theory. Chen–Li–Liu–Ruan and AGOP theory cover low-rank CMS recovery. |
| G0 | Does GCMR beat, or offer a guarantee beyond, simple baselines? | COMPLETED | **Conditional pass**: G1 diagnostic only | It loses to Naive Bayes and to max-entropy in mean Brier under shift (100 untouched seeds). `max_entropy_brier` is the minimax-Brier predictor over GCMR's own feasible set. GCMR alone gives certified no-harm (0 violations; the same certificate around NB or max-entropy never certifies). It harms 25/100 runs under label flip. |

## Positive results
- The D1 toy behaves as designed and is calibrated.
- The D0 discriminating check found a real population gap. When Y has an observed child C, the full-conditional predictive test falsely flags X3–C in 500/500 runs and biases β̂(X1X2) from 0.80 to 0.69. The structural test is unaffected (`plots/D0_full_vs_structural.png`).
- GCMR's certificate held in every feasible run, and that safety property is specific to GCMR.

## Negative results
- **The packaged D1 CSVs are not bit-reproducible** from the packaged script. They differ in regime labels, include an extra column, and use different seeds. The qualitative conclusions do reproduce.
- **The D1 pilot does not separate DICE from a good predictive model.** If Y is a sink, E[Y | all X] = E[Y | Pa(Y)], so the D1 "structural" test is just the full regression. The reduced-form comparator omits the measured mediator, which makes it a strawman.
- LQSA and PRISM are pre-empted by prior art.
- GCMR does not beat simple baselines in Brier. Under coupling shift it trails Naive Bayes by 0.028 [0.019, 0.037].
- The legacy GCMR `one_view` result depends on the SciPy version.
- Most prior-art rows were verified from the abstract only. Full text was read for Diamond (arXiv v2), MLKR, R8 (Jhawar & Wang), most of PORTAL, and parts of R10 and Plečko. The references behind each NO-GO were rechecked independently: PORTAL and Dai et al. 2022.

## Decisions → `decision.md`

## Wave 1 (runnable; all CPU)
- **D2:** cross-fitted structural estimator, redesigned around the four failure modes of predictive methods (D0 §4).
- **M1:** exact discrete LP toy with pre-registered kill criteria.
- **G1:** graph-witness ablation, plus certified variants, a true prior shift, and an assumption-violation detector.

Not runnable: L1–L3 and P1–P2 (SKIPPED_BY_GATE).
