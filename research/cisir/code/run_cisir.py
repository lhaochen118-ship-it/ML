"""CISIR wave-1 entry: python run_cisir.py '<cfg json>'  with cfg["job"] in {J0, J1, J2, J3}."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for _p in (os.path.join(HERE, "..", "..", "shared"), os.path.join(HERE, "..", "..", "..", "research", "shared")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
import jobio  # noqa: E402  (sets 1 BLAS thread per worker before numpy is imported)


def main(cfg, out):
    job = cfg.get("job")
    if job == "J0":
        import job_j0 as m
    elif job == "J1":
        import job_j1 as m
    elif job == "J2":
        import job_j2 as m
    elif job == "J3":
        import job_j3 as m
    else:
        raise ValueError(f"unknown CISIR job {job!r}")
    return m.main(cfg, out)


if __name__ == "__main__":
    jobio.run(main)
