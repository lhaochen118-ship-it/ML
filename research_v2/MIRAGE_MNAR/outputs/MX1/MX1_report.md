# MX1: MIRAGE abstention with matched keep fractions (exploratory, requested by the owner)

**Status: COMPLETED, NEGATIVE.** This run does not override a gate: M0 was NO_GO, and M1 and M2 were SKIPPED_BY_GATE.
It is not confirmatory either, because it reuses the research_v1 M4 datasets, scenarios and seeds (5 seeds). The data had therefore already been seen.

## Question
research_v1 proposal 3: does MIRAGE help with abstention if it abstains when its bound interval **crosses 0.5** (`mirage_margin`)? research_v1 M4 used the interval width instead and lost 0/6.
All rankings are compared at the same keep fraction, so that coverage cannot explain the difference.

## Setup
- **Datasets:** credit_default and magic_telescope.
- **Scenarios:** P_noshift_MNAR, Q_shift_pattern and R_MAR_to_MNAR.
- **Γ_decl:** 2.5.
- **Keep fractions:** 0.3, 0.5, 0.7 and 0.9, plus the natural fractions of the crossing rule and of conformal LAC (α = 0.1).
- **Baselines:** confidence ranking |p − 0.5| from LightGBM with native NaN handling and from MICE-LightGBM.
- **Kaggle kernels:** caohuyen74/research-v2-mx1-magic (413 s) and duckzuykobip/research-v2-mx1-credit.

## Results
Mean selective error over 5 seeds. "Cells" means (dataset × scenario × keep fraction), 36 cells in total. Each MIRAGE ranking is compared with the better of the two baselines in that cell.

| MIRAGE ranking | cells better than best baseline | mean Δ selective error |
|---|---|---|
| mirage_margin (interval crosses 0.5) | 1 / 36 | +0.0047 |
| mirage_mid_conf | 3 / 36 | +0.0035 |
| mirage_width (the M4 rule) | 1 / 36 | +0.0118 |

Natural crossing rule compared with LightGBM confidence at the same keep fraction (`k_at_mirage_crossing`):
- credit: 0.165 vs 0.164
- magic: 0.113 vs 0.104 (no-shift scenario)

The rule therefore adds nothing beyond its coverage. Conformal LAC keeps a different fraction from MIRAGE, so its natural operating point is not directly comparable. It is listed in `MX1_natural_rules.csv`.

## Conclusion
Interval-crossing abstention does not rescue MIRAGE. Ordinary confidence ranking is as good or better in 35 of 36 matched cells.
This **confirms M0 NO_GO** for MIRAGE-MNAR. Close research_v1 proposal 3 as negative and give no further compute to MIRAGE.

## Files
- `MX1_sel_err_matched.csv`
- `MX1_mirage_vs_best_baseline.csv`
- `MX1_natural_rules.csv`
- `MX1_summary.json`
- Raw output for each dataset in `<dataset>/MX1/`, with run_metadata (versions, hardware, command)
- Script: `scripts/mx1_abstention.py`; analysis: `scripts/mx1_analyze.py`
