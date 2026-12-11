r"""Gaussian-noise control, long-budget Gaussian TPCA and acceptance-test equivalence check (Table 3, Appendix A).

Experiment-1 design (5x5x4, ranks (2,2,2), N in {20,40}, rho in {0.75,2,6}, replications 0..4 = the seeds of
the paper), with the default implementation (TPCA_L1_VARIANT unset):
  --noise laplace : the data of Table 4.  New arms: g_long (Gaussian EM, 5000 iterations, tol 1e-10) and
                    l1_exact (L1-TPCA with the exact ELBO in the safeguard and no ridge; equivalence check).
                    l1 and g150 are taken from results/noise_floor/exp1_corrected_k1e-3.json.
  --noise gaussian: Gaussian-noise control, variance 2/rho = E[tau]; same seeds, factors and signal.
                    Arms l1 (as in Table 4), g150 (as in Table 4) and g_long.
Heartbeat every TPCA_HEARTBEAT_SECS seconds (default 60); results written after every run, finished runs skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

import l1_tpca_numpy as T

T.GRAM_ORDER = "c"
SHAPE, RANKS = (5, 5, 4), (2, 2, 2)
OUT = Path("results/r2_controls")
_NOW = {"s": "starting"}


def status(m):
    _NOW["s"] = m
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def heartbeat(name):
    secs = float(os.environ.get("TPCA_HEARTBEAT_SECS", "60"))
    if secs <= 0:
        return
    t0 = time.time()

    def run():
        while True:
            time.sleep(secs)
            print(f"[heartbeat {time.strftime('%H:%M:%S')}] {name} alive, elapsed {time.time() - t0:.0f}s, now: {_NOW['s']}", flush=True)

    threading.Thread(target=run, daemon=True).start()


def first_hit(path, tol):
    for j in range(1, len(path)):
        if abs(path[j] - path[j - 1]) <= tol * (1.0 + abs(path[j - 1])):
            return j
    return None


def l1(seed, **kw):
    return T.L1TPCAVBEM(RANKS, rho_init=1.0, max_iter=150, mstep_inner=5, seed=seed, exact_second_moment=True,
                        normalize_mode="balance", second_moment_method="kron", tau0_kappa=1e-3, **kw)


def fit(name, model, X, f):
    t0 = time.perf_counter()
    r = model.fit(X)
    d = {"subspace_error": T.overall_subspace_error(r.factors, f)["Err"],
         "rmse": float(np.mean(T.reconstruction_errors(X, r.mean, r.factors, r.z_means))),
         "n_iter": int(r.n_iter), "converged": bool(r.converged), "seconds": time.perf_counter() - t0}
    if name.startswith("g"):
        p = [float(v) for v in r.objective_path]
        d.update({"sigma2_hat": float(r.sigma2), "monotone_violation": bool(model.monotone_violation),
                  "first_hit_tol_1e-4": first_hit(p, 1e-4), "first_hit_tol_1e-6": first_hit(p, 1e-6)})
    else:
        d.update({"rho_hat": float(r.rho), "safeguard": {k: (v if not isinstance(v, float) or math.isfinite(v) else None)
                                                         for k, v in model.safeguard_.items()}})
    return d


def main(noise):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"exp1_{noise}.json"
    rows = json.loads(out.read_text())["rows"] if out.exists() else []
    done = {(r["N"], r["rho"], r["rep"]) for r in rows}
    for N in (20, 40):
        for rho in (0.75, 2.0, 6.0):
            for rep in range(5):
                if (N, rho, rep) in done:
                    continue
                seed = 100 + 1000 * rep + 10 * N + int(100 * rho)  # as exp1_model_specification.py
                rng = np.random.default_rng(seed)
                f = T.random_factors(SHAPE, RANKS, rng)
                if noise == "laplace":
                    X, _, _ = T.sample_l1_tpca(f, rho, N, rng)
                    arms = [("g_long", T.GaussianTPCAEM(RANKS, max_iter=5000, mstep_inner=5, seed=seed, tol=1e-10)),
                            ("l1_r1", l1(seed)),  # R1 implementation: reproduces Table 4, logs safeguard counters
                            ("l1_exact", l1(seed, elbo_mode="exact", ridge=0.0))]
                else:
                    sd = math.sqrt(2.0 / rho)
                    X = [T.multi_mode_dot(rng.normal(size=RANKS), f) + rng.normal(scale=sd, size=SHAPE) for _ in range(N)]
                    arms = [("l1", l1(seed)), ("g150", T.GaussianTPCAEM(RANKS, max_iter=150, mstep_inner=5, seed=seed)),
                            ("g_long", T.GaussianTPCAEM(RANKS, max_iter=5000, mstep_inner=5, seed=seed, tol=1e-10))]
                row = {"noise": noise, "N": N, "rho": rho, "rep": rep, "seed": seed}
                for name, m in arms:
                    status(f"{noise} N={N} rho={rho} rep={rep} {name}")
                    row[name] = fit(name, m, X, f)
                rows.append(row)
                out.write_text(json.dumps({"rows": rows}, indent=1) + "\n", encoding="utf-8")
                print("   " + " ".join(f"{k}={row[k]['subspace_error']:.5f}" for k, _ in arms), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", choices=["laplace", "gaussian"], required=True)
    a = ap.parse_args()
    heartbeat(f"r2_minimal {a.noise}")
    t0 = time.time()
    main(a.noise)
    status(f"done in {time.time() - t0:.0f}s")
