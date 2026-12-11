"""Pre-registered constants (locked by J0 into preregistration.json; J2/J3 verify they did not drift).
Source of every number: research/cisir/spec/EXPERIMENT_REGISTRY.json + RESEARCH_MASTER_PLAN.md
(sections 03, 04, 06, 07); readings of ambiguous items are in research/cisir/IMPLEMENTATION_NOTES.md."""

SYNTH = {"p": 64, "G": 8, "noise_sd": 1.0, "n_test": 4096, "amplitudes": [1.0, 0.8, 0.6],
         "x": "Rademacher, independent", "context": "balanced exact counts, independent of X"}
BUDGET = {"max_pairs": 8, "max_terms": 32, "ridge_lambda_per_n": 0.01, "standardized_columns": True,
          "families_adaptive": ["walsh", "local"], "fixed_families": ["pooled", "walsh", "local"]}
CALIBRATION = {"n_perm": 99, "alpha": 0.05, "discovery_fraction": 0.5, "split": "stratified by context",
               "statistic": "studentised max over pairs x families x k (gain / v)",
               "p_value": "(1 + #{T_perm >= T_obs}) / (1 + n_perm)"}
J2 = {"n": 2048, "null_seeds": list(range(200, 240)), "imbalance_seeds": list(range(240, 280)),
      "mixed_seeds": list(range(300, 312)), "imbalance_pi": [0.03, 0.05, 0.08, 0.12, 0.14, 0.16, 0.18, 0.24],
      "gate": {"null_any_false_max": 4, "n_null": 40, "mixed_recall_min": 0.80, "max_recall_loss_vs_raw": 0.10}}
J3 = {"seeds": list(range(400, 412)), "cells": [["mixed", 512], ["mixed", 2048], ["shared", 2048],
                                               ["localized", 2048]],
      "gate": {"min_rel_improvement_vs_best_fixed": 0.10, "paired_ci": "95% percentile bootstrap, 10000 resamples",
               "max_rel_degradation_single_family": 0.10}}
RESERVED_SEEDS = {"J6_synthetic": list(range(100, 112)), "pilot": list(range(0, 12))}
EN = {"l1_ratio": 0.5, "path_points": 100, "path_ratio": 0.01, "selection": "calibration-split MSE within budget"}
GROUP_LASSO = {"groups": "pairs (G local atoms each)", "path_points": 100, "path_ratio": 0.02}
CPU_BUDGET_HOURS = 42


def as_dict():
    return {"synthetic": SYNTH, "budget": BUDGET, "calibration": CALIBRATION, "J2": J2, "J3": J3,
            "reserved_seeds": RESERVED_SEEDS, "union_elastic_net": EN, "group_lasso": GROUP_LASSO,
            "cpu_budget_hours": CPU_BUDGET_HOURS}
