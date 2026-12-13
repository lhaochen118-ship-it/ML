# M0 — MIRAGE-MNAR prior-art and problem-gap audit (Wave 0)

**Status:** COMPLETED · **Gate:** single-outcome Gamma LP = FAIL (generic re-expression of the marginal sensitivity
model; R10 already adds pretrained predictions as LP constraints). Narrow multivariate+policy-shift sub-problem =
CONTINUE to M1 **as an exact CPU toy only, with kill criteria fixed in advance.**

## What is not new
* The Gamma pattern-mixture bound for one binary outcome is closed form: with p = P(Y=1|R=1,x),
  q = P(Y=1|R=0,x) ∈ [p/(p+Γ(1−p)), Γp/(Γp+1−p)], and the population mean is monotone in q. The packaged
  `MIRAGE_Sensitivity_Illustration.csv` is exactly this formula (e.g. Γ=2: [0.635, 0.749]) — an illustration, not a method.
* For K-valued outcomes it is the MSM linear-fractional program solved by a quantile threshold (Zhao–Small–Bhattacharya 2019; Dorn & Guo 2023).
* Pretrained-model predictions as weak shadow constraints in an LP with bounded-odds relaxation: R10 (cite v3 title).
* Prediction-risk bounds under a bounded MNAR outcome: Rambachan–Coston–Kennedy (T2); minimax-regret over MSM sets: Kallus & Zhou 2018.

## Narrowest defensible gap (candidate, unproven)
"For non-monotone multivariate MNAR data with a bounded-odds (Γ) sensitivity model, sharp bounds on the
deployment risk and minimax regret of prediction/decision rules when the deployment missingness policy differs
from training, obtained from a joint LP over the shared full-data law; shown to be strictly tighter than
per-pattern MSM bounds, with a robust rule that differs from both plug-in and per-pattern-robust rules."
Closest competitor to frame against: Stokes et al. 2025 (T1, point-identified MNAR domain adaptation).

## M1 kill criteria (fixed before running)
* (a) If, over a grid of Γ ∈ {1,2,4,8,16} and train/deploy mask-policy pairs, the joint-LP bounds on deployment risk equal
  the per-pattern closed-form MSM bounds (gap < 1e-6) → NO_GO.
* (b) If the minimax-regret decision equals the per-pattern worst-case decision in every instance → NO_GO.
* (c) Pretrained predictions are not a selling point (R10); at most an optional extra constraint.

## Open checks before M1
Full text of T7 (Fan et al. AISTATS 2026), T1 (Stokes et al.) and T2 (Rambachan et al.) for any multivariate-mask or deployment-shift extension.
