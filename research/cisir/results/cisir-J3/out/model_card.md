# CISIR model card (J3, synthetic mechanism study)

**Model.** Context-Indexed Sparse Interaction Routing: per pair (i,j) the context-indexed conditional
moments M_ij,g are expanded in a library of context bases {Walsh (weighted QR), local one-hot}; each
pair keeps the family and top-k atoms maximising the MDL-type gain; pairs are nominated on a
discovery split and confirmed on a calibration split with a within-context permutation max-T test
(99 permutations, alpha 0.05); budget <= 8 pairs / 32 atoms; ridge refit on standardized atoms with lambda/n = 0.01; unseen context -> pooled component.

**Intended use / scope.** Tabular regression with a categorical context observed at train and inference.
This card covers ONLY synthetic generator-matched regimes (Rademacher X independent of a balanced context,
p=64, G=8); it is not evidence about real data, correlated features, imbalance or misspecification (J4/J5).

**Data.** cells [('mixed', 512), ('mixed', 2048), ('shared', 2048), ('localized', 2048)], seeds 400..411, test n 4096; noise sd 1; amplitudes 1/.8/.6.

**Dependencies.** {"prereg_scope": "synthetic_and_real", "prereg_sha256": "d569924826ff9bad2311253a7f07f503c6f967e5eaedfe811ecd4d7b62425575", "j2_null_calibrated": {"any_false": 0, "n": 40, "rate": 0.0, "clopper_pearson_95": [0.0, 0.08809730287880237], "mean_false_pairs": 0.0}}

## Mean excess MSE (lower is better)

| cell | cisir | fixed_pooled | fixed_walsh | fixed_local | global_select | union_enet | union_enet_refit | group_lasso | group_lasso_refit | union_enet_refit_natural | group_lasso_refit_natural | cisir_raw | oracle_pairs_local |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_n512 | 0.2238 | 1.0156 | 0.2607 | 0.2245 | 0.2086 | 0.4995 | 0.0150 | 0.4680 | 0.0565 | 0.2349 | 0.0565 | 0.0349 | 0.0565 |
| mixed_n2048 | 0.0057 | 0.9889 | 0.0077 | 0.0125 | 0.0081 | 0.1290 | 0.0045 | 0.0958 | 0.0146 | 0.0288 | 0.0146 | 0.0099 | 0.0146 |
| shared_n2048 | 0.0045 | 0.0042 | 0.0045 | 0.0156 | 0.0042 | 0.1242 | 0.0052 | 0.0969 | 0.0156 | 0.0321 | 0.0156 | 0.0074 | 0.0156 |
| localized_n2048 | 0.0054 | 1.8179 | 0.0159 | 0.0054 | 0.0054 | 0.1221 | 0.0051 | 0.0883 | 0.0159 | 0.0236 | 0.0159 | 0.0150 | 0.0159 |

## Gate

```
{
 "cells": {
  "mixed_n512": {
   "means_excess_mse": {
    "cisir": 0.22384034755668145,
    "fixed_pooled": 1.0156154338818066,
    "fixed_walsh": 0.2607499276448771,
    "fixed_local": 0.22449270743286096,
    "global_select": 0.2085992285900579,
    "union_enet": 0.49947484365665024,
    "union_enet_refit": 0.014994297060198126,
    "group_lasso": 0.46801006315662835,
    "group_lasso_refit": 0.05648901584240995,
    "union_enet_refit_natural": 0.23487430591437933,
    "group_lasso_refit_natural": 0.05648901584240995,
    "cisir_raw": 0.03494134025673202,
    "oracle_pairs_local": 0.05648901584240995
   },
   "best_fixed": "fixed_local",
   "rel_improvement_vs_best_fixed": 0.0029059290327931864,
   "paired_ci_improvement": [
    -0.06517849335255145,
    0.03875980180514184
   ],
   "primary_ok": false,
   "best_union": "union_enet_refit",
   "paired_ci_vs_union": [
    -0.30129763681456667,
    -0.11260036340681444
   ],
   "beats_union": false,
   "terms_cisir": 3.0833333333333335,
   "terms_union": 3.0833333333333335,
   "paired_ci_terms_saved_vs_union": [
    -1.4166666666666667,
    0.9166666666666666
   ],
   "false_pairs_cisir": 0.0,
   "false_pairs_union": 0.0,
   "complexity_advantage": false,
   "union_criterion_ok": false
  },
  "mixed_n2048": {
   "means_excess_mse": {
    "cisir": 0.005711066772896984,
    "fixed_pooled": 0.9889141062278184,
    "fixed_walsh": 0.0076863843960606045,
    "fixed_local": 0.012476834520970351,
    "global_select": 0.008087043746280125,
    "union_enet": 0.12898222427659942,
    "union_enet_refit": 0.004469928298746916,
    "group_lasso": 0.09577791615894428,
    "group_lasso_refit": 0.014646176242637171,
    "union_enet_refit_natural": 0.028813333251805868,
    "group_lasso_refit_natural": 0.014646176242637171,
    "cisir_raw": 0.009867354993166948,
    "oracle_pairs_local": 0.014646176242637171
   },
   "best_fixed": "fixed_walsh",
   "rel_improvement_vs_best_fixed": 0.25698918000718285,
   "paired_ci_improvement": [
    0.0010123203536115443,
    0.00308494368672672
   ],
   "primary_ok": true,
   "best_union": "union_enet_refit",
   "paired_ci_vs_union": [
    -0.002882353679735125,
    0.0003911408225918975
   ],
   "beats_union": false,
   "terms_cisir": 6.333333333333333,
   "terms_union": 3.25,
   "paired_ci_terms_saved_vs_union": [
    -5.75,
    -0.75
   ],
   "false_pairs_cisir": 0.0,
   "false_pairs_union": 0.0,
   "complexity_advantage": false,
   "union_criterion_ok": false
  },
  "shared_n2048": {
   "means_excess_mse": {
    "cisir": 0.004510084779997463,
    "fixed_pooled": 0.004202891245070975,
    "fixed_walsh": 0.004510084779997463,
    "fixed_local": 0.01557428569952024,
    "global_select": 0.004202891245070975,
    "union_enet": 0.12416114982834547,
    "union_enet_refit": 0.005182237936738425,
    "group_lasso": 0.09685626146180537,
    "group_lasso_refit": 0.015574285699520228,
    "union_enet_refit_natural": 0.03208892269173181,
    "group_lasso_refit_natural": 0.015574285699520228,
    "cisir_raw": 0.007358157776570749,
    "oracle_pairs_local": 0.015574285699520228
   },
   "best_comparator": "fixed_pooled",
   "rel_degradation_vs_best_comparator": 0.07309100260130563,
   "no_large_degradation": true
  },
  "localized_n2048": {
   "means_excess_mse": {
    "cisir": 0.005391965498979465,
    "fixed_pooled": 1.817921904829718,
    "fixed_walsh": 0.015907615615449348,
    "fixed_local": 0.005391965498979465,
    "global_select": 0.005391965498979465,
    "union_enet": 0.1220955730851333,
    "union_enet_refit": 0.0050607167751887654,
    "group_lasso": 0.08825134098392808,
    "group_lasso_refit": 0.015907613895017218,
    "union_enet_refit_natural": 0.023559582916606727,
    "group_lasso_refit_natural": 0.015907613895017218,
    "cisir_raw": 0.014953409182582299,
    "oracle_pairs_local": 0.015907613895017218
   },
   "best_comparator": "union_enet_refit",
   "rel_degradation_vs_best_comparator": 0.0654549026364637,
   "no_large_degradation": true
  }
 },
 "primary_mixed_ok": true,
 "primary_ok_at_n": [
  2048
 ],
 "single_family_no_degradation": true,
 "union_criterion_ok": false,
 "pass": false
}
```

**Limitations.** Generator families coincide with the dictionary families (favourable to per-pair
selection by construction); no additive nuisance in the generator, so the nuisance residual branch was
not justified and not run; union-EN and group-lasso use one fixed l1_ratio / path and calibration-split
selection of the penalty (no extra tuning); oracle rows are diagnostic only.

## Example fitted CISIR model (first mixed seed, serialised schema)

```json
{"schema": "cisir-model-1.0", "selection": [{"pair_index": 373, "pair": [6, 17], "family": "walsh", "atoms": [0]}, {"pair_index": 612, "pair": [10, 38], "family": "walsh", "atoms": [2]}, {"pair_index": 1076, "pair": [20, 27], "family": "local", "atoms": [5]}], "coef": [0.9738656180545361, 0.8042493370955924, 0.5710407287062766], "intercept": -0.005798374986541484, "lam_per_n": 0.01, "unseen_context": "pooled_component"}
```
