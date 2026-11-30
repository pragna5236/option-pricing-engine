"""Reproduce every number and figure in this project: python run_experiments.py (about 20 s)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pricing as P

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
S, K, T, r, sig = 100.0, 100.0, 1.0, 0.05, 0.2
bs_call, bs_put = P.bs_price(S, K, T, r, sig, kind="call"), P.bs_price(S, K, T, r, sig, kind="put")

# 1. Binomial convergence to Black-Scholes, and the American put premium
rows = []
for N in [10, 25, 50, 100, 250, 500, 1000, 2000, 5000]:
    c = P.binomial_crr(S, K, T, r, sig, N)
    rows.append({"N": N, "crr_call": c, "abs_error": abs(c - bs_call),
                 "crr_european_put": P.binomial_crr(S, K, T, r, sig, N, kind="put"),
                 "crr_american_put": P.binomial_crr(S, K, T, r, sig, N, kind="put", american=True)})
conv = pd.DataFrame(rows)
conv.to_csv(OUT / "binomial_convergence.csv", index=False)

# 2. Monte Carlo variance reduction (same seed, 200,000 draws or paths)
n = 200_000
rows = []
def add(name, product, res, base):
    rows.append({"product": product, "method": name, "price": res[0], "std_error": res[1],
                 "variance_reduction_vs_plain": (base[1] / res[1]) ** 2})
base = P.mc_european(S, K, T, r, sig, n)
for name, kw in [("Plain", {}), ("Antithetic", {"antithetic": True}), ("Control variate", {"control": True}),
                 ("Antithetic + control", {"antithetic": True, "control": True})]:
    add(name, "European call", P.mc_european(S, K, T, r, sig, n, **kw), base)
abase = P.mc_asian_arithmetic(S, K, T, r, sig, 100_000, 50)
add("Plain", "Arithmetic Asian call", abase, abase)
add("Geometric control variate", "Arithmetic Asian call", P.mc_asian_arithmetic(S, K, T, r, sig, 100_000, 50, control=True), abase)
vr = pd.DataFrame(rows)
vr.to_csv(OUT / "variance_reduction.csv", index=False)

# 3. Greeks: analytic vs central finite differences
g = P.bs_greeks(S, K, T, r, sig)
h = 1e-4
fd = {"delta": (P.bs_price(S + h, K, T, r, sig) - P.bs_price(S - h, K, T, r, sig)) / (2 * h),
      "gamma": (P.bs_price(S + h, K, T, r, sig) - 2 * bs_call + P.bs_price(S - h, K, T, r, sig)) / h**2,
      "vega": (P.bs_price(S, K, T, r, sig + h) - P.bs_price(S, K, T, r, sig - h)) / (2 * h),
      "theta": -(P.bs_price(S, K, T + h, r, sig) - P.bs_price(S, K, T - h, r, sig)) / (2 * h),
      "rho": (P.bs_price(S, K, T, r + h, sig) - P.bs_price(S, K, T, r - h, sig)) / (2 * h)}
pd.DataFrame({"analytic": g, "finite_difference": fd}).to_csv(OUT / "greeks_check.csv", index_label="greek")

# 4. Figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(conv.N, conv.abs_error, "o-", color="#1c5fd4"); ax[0].set_xlabel("Tree steps N"); ax[0].set_ylabel("|CRR - Black-Scholes|")
ax[0].set_title("Binomial tree converges to Black-Scholes")
ns = [1_000, 10_000, 100_000, 1_000_000]
for label, kw, col in [("Plain", {}, "#d9480f"), ("Antithetic", {"antithetic": True}, "#2b8a3e"), ("Control variate", {"control": True}, "#1c5fd4")]:
    ax[1].loglog(ns, [P.mc_european(S, K, T, r, sig, m, **kw)[1] for m in ns], "o-", color=col, label=label)
ax[1].set_xlabel("Monte Carlo draws"); ax[1].set_ylabel("Standard error"); ax[1].set_title("Monte Carlo error and variance reduction"); ax[1].legend(frameon=False)
for a in ax: a.grid(alpha=.25, which="both")
fig.tight_layout(); fig.savefig(OUT / "convergence.png", dpi=130, facecolor="white")

json.dump({"bs_call": bs_call, "bs_put": bs_put, "params": dict(S=S, K=K, T=T, r=r, sigma=sig)}, open(OUT / "summary.json", "w"), indent=1)
print(conv.round(5).to_string(index=False)); print(vr.round(5).to_string(index=False)); print(f"BS call {bs_call:.6f} put {bs_put:.6f}")
