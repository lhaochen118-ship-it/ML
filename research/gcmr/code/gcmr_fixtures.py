"""Smoke-test fixtures (tests only): tiny synthetic archives in the REAL file formats of the K0-locked benchmarks
(adult.zip, bank+marketing.zip, a csv stand-in for the default-credit .xls, CivilComments tar.gz) and a K0-style
benchmark manifest built with the K0 parsers + lock() -> exercises download, sha256 and split-hash verification."""
import io, json, tarfile, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd


def _adult(rng, n):
    sex = rng.choice(["Male", "Female"], n)
    age = rng.integers(18, 80, n)
    edu = rng.integers(1, 16, n)
    hours = rng.integers(10, 70, n)
    z = .04 * (age - 40) + .3 * edu - 3 + .03 * (hours - 40) + .5 * (sex == "Male")
    y = rng.random(n) < 1 / (1 + np.exp(-z))
    rows = []
    for i in range(n):
        rows.append(", ".join(map(str, [age[i], rng.choice(["Private", "Self-emp", "?"]), rng.integers(1e4, 1e5),
                                         "Bachelors", edu[i], rng.choice(["Married", "Never-married"]),
                                         rng.choice(["Sales", "Tech", "?"]), rng.choice(["Husband", "Own-child"]),
                                         rng.choice(["White", "Black"]), sex[i], rng.choice([0, 0, 5000]), 0, hours[i],
                                         rng.choice(["United-States", "Mexico"]), ">50K" if y[i] else "<=50K"])))
    h = n * 2 // 3
    test = "|1x3 Cross validator\n" + "\n".join(r.replace("50K", "50K.") for r in rows[h:]) + "\n"
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("adult.data", "\n".join(rows[:h]) + "\n")
        z.writestr("adult.test", test)
    return b.getvalue()


def _bank(rng, n):
    age = rng.integers(18, 90, n)
    camp = rng.integers(1, 10, n)
    eur = rng.normal(3, 1.5, n)
    z = .03 * (age - 40) - .3 * camp - .6 * eur + 1.5
    y = rng.random(n) < 1 / (1 + np.exp(-z))
    df = pd.DataFrame({"age": age, "job": rng.choice(["admin.", "technician"], n), "marital": "married",
                       "education": rng.choice(["basic.4y", "university.degree"], n), "default": "no",
                       "housing": rng.choice(["yes", "no"], n), "loan": "no", "contact": rng.choice(["cellular",
                                                                                                    "telephone"], n),
                       "month": rng.choice(["may", "jun"], n), "day_of_week": "mon", "duration": rng.integers(1, 999, n),
                       "campaign": camp, "pdays": 999, "previous": 0, "poutcome": "nonexistent",
                       "emp.var.rate": 1.1, "cons.price.idx": 93.9, "cons.conf.idx": -36.4, "euribor3m": eur,
                       "nr.employed": 5191.0, "y": np.where(y, "yes", "no")})
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("bank-additional/bank-additional-full.csv", df.to_csv(sep=";", index=False))
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("bank-additional.zip", inner.getvalue())
    return b.getvalue()


def _default(rng, n):
    lim = rng.integers(1, 50, n) * 1e4
    pay = rng.integers(-2, 4, (n, 6))
    z = -1 + .6 * pay[:, 0] - 3e-6 * lim
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    d = {"ID": np.arange(1, n + 1), "LIMIT_BAL": lim, "SEX": rng.integers(1, 3, n), "EDUCATION": rng.integers(1, 4, n),
         "MARRIAGE": rng.integers(1, 3, n), "AGE": rng.integers(21, 70, n)}
    for j, c in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
        d[c] = pay[:, j]
    for i in range(1, 7):
        d[f"BILL_AMT{i}"] = rng.integers(0, 1e5, n)
        d[f"PAY_AMT{i}"] = rng.integers(0, 1e4, n)
    d["default payment next month"] = y
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("default_credit.csv", pd.DataFrame(d).to_csv(index=False))
    return b.getvalue()


WORDS_TOX = ["idiot", "stupid", "hate", "dumb", "trash"]
WORDS_OK = ["thanks", "good", "article", "agree", "interesting", "policy", "city", "people"]
IDENT = ["male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white"]


def _civil(rng, n):
    split = rng.choice(["train", "val", "test"], n, p=[.6, .1, .3])
    idm = rng.random((n, len(IDENT))) < .08
    tox = np.clip(rng.beta(1, 5, n) + .2 * idm.any(1), 0, 1)
    txt = [" ".join(rng.choice(WORDS_TOX if t >= .5 and rng.random() < .8 else WORDS_OK, rng.integers(3, 12)))
           for t in tox]
    df = pd.DataFrame({"comment_text": txt, "split": split, "toxicity": tox})
    for j, c in enumerate(IDENT):
        df[c] = idm[:, j].astype(float)
    raw = df.to_csv().encode()
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:gz") as tf:
        ti = tarfile.TarInfo("./all_data_with_identities.csv")
        ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))
    return b.getvalue()


def build(td, n=1500, seed=0, civil_n=4000):
    """write archives + benchmark_manifest.json under td/results/gcmr-K0/out; returns (manifest_dir, urls)."""
    import k0_benchmark as k0
    import gcmr_real as gr
    td = Path(td)
    td.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    specs = {"uci_adult": (_adult(rng, n), "adult"), "uci_bank_marketing": (_bank(rng, n), "bank"),
             "uci_default_credit": (_default(rng, n), "default_csv"),
             "wilds_civilcomments_v1.0": (_civil(rng, civil_n), "civilcomments")}
    man = {"split_seed": k0.SPLIT_SEED, "k5_natural_preference": ["wilds_civilcomments_v1.0", "uci_gas_sensor_drift"],
           "datasets": {}, "smoke": True}
    urls = {}
    for name, (raw, parser) in specs.items():
        p = td / f"{name}.bin"
        p.write_bytes(raw)
        urls[name] = p.as_uri()
        fn = gr.PARSERS_EXTRA.get(parser) or k0.PARSERS[parser]
        df, files, info = fn(p)
        base, nat = k0.lock(df, info)
        man["datasets"][name] = {"url": p.as_uri(), "parser": parser, "status": "locked", "eligible": True,
                                 "download": {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)},
                                 "member_sha256": files, "n_rows": int(len(df)), "base_split": base,
                                 "natural_split": nat}
    od = td / "results" / "gcmr-K0" / "out"
    od.mkdir(parents=True, exist_ok=True)
    (od / "benchmark_manifest.json").write_text(json.dumps(man, default=str))
    (od / "gate.json").write_text(json.dumps({"status": "PASS"}))
    return od, urls
