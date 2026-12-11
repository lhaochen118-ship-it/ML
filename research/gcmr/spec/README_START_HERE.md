# GCMR Research Handoff V3.0
Independent third research direction. Branch proposal: `research/gcmr-v3`.

1. Verify SHA256SUMS and read RESEARCH_MASTER_PLAN.md and PDF.
2. Read registry and dependency graph; start K0 and K1 in parallel.
3. Reproduce: `pip install -r requirements.txt`, `OPENBLAS_NUM_THREADS=1 python pilot.py`, `python graph_check.py`.
4. Never treat proposal as validated novelty. Pilot only tests core projection, not graph-aware selection.
5. Follow sparse configuration rule, no Cartesian search, no target-label fitting.
6. Record failed/skipped jobs and all negative evidence; gate dependent work immediately.
