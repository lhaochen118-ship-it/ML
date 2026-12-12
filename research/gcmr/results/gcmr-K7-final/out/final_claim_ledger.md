# GCMR final claim ledger (K7-final)

Generated 2026-12-12T02:24:35Z. Research ledger, not a publication or acceptance claim.

## Job outcomes

| Job | Status | Decision |
|---|---|---|
| gcmr-K0 | PASS | K0 PASS: no full equivalence in the 5 works read (gap = graph-budgeted transported-moment certificate; weak evidence, see limitations); 5 benchmark(s) locked: ['uci_adult', 'uci_bank_marketing', 'uci_default_credit', 'uc |
| gcmr-K2 | PASS | K2 PASS: graph-aware witness selection beats fixed/random and does not lose to max-certificate-only. |
| gcmr-K3 | PASS | K3 PASS: certificate useful under valid coupling shift, never violated on feasible labels, IID safe. Label-flip harm reported separately; no detection claim. |
| gcmr-K4 | FAIL | K4 FAIL: registry criterion not met on every dataset (or conditional degradation) -> stop the practical-effectiveness claim; K6 is skipped by the launcher. |
| gcmr-K5 | FAIL | K5 FAIL: source audit does not support Assumption A and/or no conditional improvement -> natural-shift claim dropped; GCMR claims limited to controlled shift. Environments whose drift exceeds the budget are reported inva |
| gcmr-K6 | SKIPPED_OR_NOT_RUN (no outputs bundled) | - |
| gcmr-K7-theory (re-run here) | PASS | numerical checks of theory_notes.md |

Skipped / failed / blocked branches: {"gcmr-K4": "FAIL", "gcmr-K5": "FAIL", "gcmr-K6": "SKIPPED_OR_NOT_RUN (no outputs bundled)"}

## GO / NO-GO

- **paper_method_graph_aware_selection**: NO-GO
- **practical_controlled_shift_claim**: NO-GO (K4 not PASS)
- **generalization_locked_confirmation**: NO-GO (K4/K6 not both PASS)
- **natural_shift_claim**: NO-GO: claims limited to controlled shift (K5 not PASS)
- **theory_as_contribution**: NO-GO as standalone contribution: T1/T3/T4/T5 are known or standard facts (contribution matrix)
- **acceptance_claim**: never claimed

NO-GO reasons:
- gcmr-K4 = FAIL (real controlled-shift benefit not established)
- gcmr-K6 = SKIPPED_OR_NOT_RUN (no outputs bundled) (locked confirmation not established)

## Hypotheses

| H | Verdict |
|---|---|
| H01 | supported: proved (T1) + no violation in K1 (implied PASS: K2/K3 depend on it), K2-K6 and C1 |
| H02 | supported under IID: K3 no violation on feasible labels (max 0.00000); C1 event-E rate reported in theory_checks.json |
| H03 | supported: proved (T3); K2 and C2 bridge checks 0 failures |
| H04 | supported with qualification: cycle ambiguity needs capacity slack (K2: 32 capacity-binding cases) |
| H05 | synthetic: K2 width ratio vs fixed 0.677, vs random 0.704; real: K4 rule {'uci_adult': False, 'uci_bank_marketing': False, 'pooled': False} |
| H06 | weak: K2 passed only via the pre-registered 0.0005 same-certificate tolerance (graph-aware median certificate 0.00071 vs max-cert-only 0.00088, all ~1e-3); real-data rule: False |
| H07 | not tested (backlog; no surrogate needed at 4x4) |
| H08 | synthetic supported (K3 PASS); real controlled shift: K4 = FAIL |
| H09 | supported conditionally: K3 IID median degradation 0 at both n |
| H10 | supported (impossibility T4); K3 label flip: {'labels_feasible': 0, 'changed': 13, 'degraded': 6, 'n': 24, 'mean_gain': -0.0020520962999666333} |
| H11 | partially: monotonicity proved; natural-shift budget audit K5 = FAIL |
| H12 | partial: one-partition GCMR == post-hoc LLP proportion projection (C5, exact); risk-DRO == max-entropy != GCMR; two-partition transported-moment setting not found in the works read (weak evidence) |
| H13 | K4 = FAIL, K6 = SKIPPED_OR_NOT_RUN (no outputs bundled) |
| H14 | K5 = FAIL |
| H15 | NO-GO (see reasons) |

## Honest caveats

- K2 passed only via the pre-registered 0.0005 same-certificate tolerance: graph-aware median certificate 0.00071 vs max-certificate-only 0.00088 (all certificates on the ~1e-3 scale); its win is on width W, not certificate.
- K3: naive Bayes had clearly better raw Brier than GCMR under valid coupling shift (NB 0.133 vs GCMR 0.172 at n=12000; NB 0.133 vs GCMR 0.219 at n=1000). GCMR is a safe repair of a given anchor, not the best predictor.
- K3: GCMR median certificate was 0.00000 at n=1000 (useful only at n=12000: 0.00388).
- All guarantees are transductive (observed target batch) and need IID sampling within domains; label flips are invisible from X_t (H10).
- Prior-art audit is partial (theory_notes.md, limitations): overlapping-bag LLP (Saket) and the statistical-matching literature were not read in full.
- Wave-1 gates are unchanged; nothing in this ledger re-tunes or re-gates them.
- K4 per dataset: uci_adult: envs with >=2% reduction 1/3, median cert 0.00000, CI 0.00084..0.00387; uci_bank_marketing: envs with >=2% reduction 0/3, median cert 0.00000, CI 0.00016..0.00078
- K5 (wilds_civilcomments_v1.0): budget d 0.35543, audit supports A = False, conditional gain CI {'mean': 0.0, 'lo': 0.0, 'hi': 0.0, 'n': 15}

## Contribution matrix

See theory_notes.md §T7 (shipped alongside). Paper-level novelty rests only on graph-aware budgeted witness selection (H06); everything else is known or standard.
