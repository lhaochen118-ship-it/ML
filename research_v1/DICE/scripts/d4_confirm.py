"""D4 — DICE locked confirmatory replication (Wave 3). Config: DICE/configs_locked_D4.yaml (locked before running).
Run: python d4_confirm.py --part synthetic|real --out ../outputs/D4
"""
import argparse, os, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from runmeta import RunRecorder  # noqa: E402
from d3_stress import screen, K  # noqa: E402
from d2_fdr_screen import bh, by  # noqa: E402

Q = 0.10
TRUE = [(0, 6), (4, 8)]
TRAPS = {"curvature": (1, 2), "transitive": (5, 8)}


def gen(n, rng, p=10, rho=0.5):
    L = np.empty((n, p)); L[:, 0] = rng.standard_normal(n)
    for k in range(1, p):
        L[:, k] = rho * L[:, k - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    X = np.digitize(L, [-0.4307, 0.4307]).astype(float)
    X[:, 5] = np.where(rng.random(n) < 0.85, X[:, 4], rng.integers(0, K, n))
    y = (1.0 * (X[:, 1] - 1) ** 2 + 0.7 * X[:, 0] + 0.9 * (X[:, 0] - 1) * (X[:, 6] - 1)
         - 0.8 * (X[:, 4] - 1) * (X[:, 8] - 1) + 0.5 * X[:, 9] + rng.standard_normal(n))
    return X, y


def synthetic(out):
    rows = []
    for s in range(1000000, 1000040):
        X, y = gen(6000, np.random.default_rng(s))
        pairs, pv, ov = screen(X, y, s)
        truth = np.array([pr in TRUE for pr in pairs])
        for meth, p in pv.items():
            for proc, f in (("BH", bh), ("BY", by)):
                rej = f(p, Q); R, V = rej.sum(), (rej & ~truth).sum()
                rows.append(dict(seed=s, method=meth, proc=proc, fdp=V / max(R, 1), power=rej[truth].mean(),
                                 curvature_trap=bool(rej[pairs.index(TRAPS["curvature"])]),
                                 transitive_trap=bool(rej[pairs.index(TRAPS["transitive"])]), overlap=float(ov.mean())))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "d4_synthetic_raw.csv"), index=False)
    agg = df.groupby(["method", "proc"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    agg.to_csv(os.path.join(out, "d4_synthetic_summary.csv"), index=False)
    print(agg.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def real(out):
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=287, as_frame=True, parser="auto").frame
    ycol = "quality" if "quality" in df.columns else df.columns[-1]
    F = df.drop(columns=[ycol]).select_dtypes(include="number")
    X = np.stack([pd.qcut(F[c].rank(method="first"), K, labels=False).values for c in F.columns], 1).astype(float)
    y = pd.to_numeric(df[ycol]).values.astype(float); y = (y - y.mean()) / y.std()
    rows = []
    for r in range(20):
        sub = np.random.default_rng(2000 + r).permutation(len(y))[: len(y) // 2]
        pairs, pv, ov = screen(X[sub], y[sub], 2000 + r)
        for meth, p in pv.items():
            rej = bh(p, Q)
            rows += [dict(rep=r, method=meth, pair=f"{F.columns[a]}x{F.columns[b]}", selected=bool(rej[k]), overlap=float(ov[k]))
                     for k, (a, b) in enumerate(pairs)]
    d = pd.DataFrame(rows); d.to_csv(os.path.join(out, "d4_real_results.csv"), index=False)
    st = d.groupby(["method", "pair"]).agg(sel_freq=("selected", "mean"), overlap=("overlap", "mean")).reset_index()
    st.to_csv(os.path.join(out, "d4_real_stability.csv"), index=False)
    print(st[st.sel_freq >= 0.8].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["synthetic", "real"], required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs", "D4"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    with RunRecorder(f"D4_{a.part}", out, seed=None):
        synthetic(out) if a.part == "synthetic" else real(out)
