# Why the self-written "Diamond-style" pair-knockoff baseline was dropped (smoke test, 2026-12-13)

One smoke replicate (p=20, sparse_direct, n=2000): naive pair-knockoff filter (Gaussian equicorrelated knockoffs,
LightGBM on [X, X~], W_ij = I(i,j) - I(i~,j~), knockoff+) rejected 49 pairs at q=0.05 with 45 false (FDP 0.92);
DSI-flex/BH rejected 4/4 direct pairs with 0 false.

Cause (structural, not a bug in thresholding): feature-level knockoffs only certify FEATURE nulls. A pair of two
important but additively-acting features is a null for the interaction hypothesis but NOT a knockoff null: the
tree model uses the real features (and creates small spurious interactions among them), while their knockoffs are
unused (importance exactly 0), so W_ij > 0 systematically. Diamond addresses this with non-additivity distillation;
a faithful comparison therefore needs the official Diamond implementation. Moved to D5 (as planned in V2.0 §6).
Do NOT report this naive filter as "Diamond".
