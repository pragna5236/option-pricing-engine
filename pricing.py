"""Option pricing three ways: Black-Scholes closed form, CRR binomial tree, and Monte Carlo
(antithetic and control variates, plus an arithmetic Asian option with a geometric control variate).

Conventions: S spot, K strike, T years, r continuous risk-free rate, q continuous dividend yield,
sigma annual volatility. kind is "call" or "put". Vega is per 1.00 of volatility and rho per 1.00 of rate.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _kind(kind: str) -> int:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return 1 if kind == "call" else -1


def _validate(S: float, K: float, T: float, sigma: float) -> None:
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive")
    if T < 0 or sigma < 0:
        raise ValueError("T and sigma must be non-negative")


def _d1d2(S, K, T, r, sigma, q):
    sd = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sd
    return d1, d1 - sd


def bs_price(S, K, T, r, sigma, q=0.0, kind="call") -> float:
    _validate(S, K, T, sigma)
    w = _kind(kind)
    if T == 0 or sigma == 0:                       # deterministic forward: discounted intrinsic value
        return float(max(w * (S * np.exp(-q * T) - K * np.exp(-r * T)), 0.0))
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    return float(w * (S * np.exp(-q * T) * norm.cdf(w * d1) - K * np.exp(-r * T) * norm.cdf(w * d2)))


def bs_greeks(S, K, T, r, sigma, q=0.0, kind="call") -> dict[str, float]:
    _validate(S, K, T, sigma)
    if T == 0 or sigma == 0:
        raise ValueError("Greeks need T > 0 and sigma > 0")
    w = _kind(kind)
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    eq, er, pdf = np.exp(-q * T), np.exp(-r * T), norm.pdf(d1)
    theta = (-S * eq * pdf * sigma / (2 * np.sqrt(T))
             - w * r * K * er * norm.cdf(w * d2) + w * q * S * eq * norm.cdf(w * d1))
    return {"delta": float(w * eq * norm.cdf(w * d1)), "gamma": float(eq * pdf / (S * sigma * np.sqrt(T))),
            "vega": float(S * eq * pdf * np.sqrt(T)), "theta": float(theta),
            "rho": float(w * K * T * er * norm.cdf(w * d2))}


def implied_vol(price, S, K, T, r, q=0.0, kind="call") -> float:
    """Invert Black-Scholes with Brent's method; raises if the price violates no-arbitrage bounds."""
    lo, hi = 1e-6, 5.0
    f = lambda s: bs_price(S, K, T, r, s, q, kind) - price
    if not f(lo) <= 0 <= f(hi):
        raise ValueError("price outside the no-arbitrage range for sigma in [1e-6, 5]")
    return float(brentq(f, lo, hi, xtol=1e-12))


def binomial_crr(S, K, T, r, sigma, N, q=0.0, kind="call", american=False) -> float:
    """Cox-Ross-Rubinstein tree with N steps (vectorised backward induction)."""
    _validate(S, K, T, sigma)
    if N < 1 or T == 0 or sigma == 0:
        raise ValueError("need N >= 1, T > 0 and sigma > 0")
    w = _kind(kind)
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("risk-neutral probability outside (0, 1); increase N or check inputs")
    disc = np.exp(-r * dt)
    payoff = lambda s: np.maximum(w * (s - K), 0.0)
    values = payoff(S * u ** (2 * np.arange(N + 1) - N))        # index k = number of up moves
    for step in range(N - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
        if american:
            values = np.maximum(values, payoff(S * u ** (2 * np.arange(step + 1) - step)))
    return float(values[0])


def mc_european(S, K, T, r, sigma, n, q=0.0, kind="call", seed=0, antithetic=False, control=False):
    """Monte Carlo price and standard error. With antithetic=True the n draws are n/2 averaged pairs;
    control=True uses the discounted terminal price (known mean) as a control variate."""
    _validate(S, K, T, sigma)
    w = _kind(kind)
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    z = rng.standard_normal(n // 2 if antithetic else n)

    def terminal(zz):
        return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * zz)

    st = terminal(z)
    x, y = disc * np.maximum(w * (st - K), 0.0), disc * st
    if antithetic:
        st2 = terminal(-z)
        x, y = 0.5 * (x + disc * np.maximum(w * (st2 - K), 0.0)), 0.5 * (y + disc * st2)
    if control:
        beta = np.cov(x, y)[0, 1] / np.var(y, ddof=1)
        x = x - beta * (y - S * np.exp(-q * T))
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def geometric_asian_price(S, K, T, r, sigma, n_fix, q=0.0, kind="call") -> float:
    """Closed-form price of a discretely monitored geometric-average Asian option (n_fix equally spaced dates)."""
    _validate(S, K, T, sigma)
    w = _kind(kind)
    n = n_fix
    m = np.log(S) + (r - q - 0.5 * sigma**2) * T * (n + 1) / (2 * n)
    v = sigma**2 * T * (n + 1) * (2 * n + 1) / (6 * n**2)
    sv = np.sqrt(v)
    d1 = (m + v - np.log(K)) / sv
    d2 = d1 - sv
    return float(np.exp(-r * T) * w * (np.exp(m + 0.5 * v) * norm.cdf(w * d1) - K * norm.cdf(w * d2)))


def mc_asian_arithmetic(S, K, T, r, sigma, n_paths, n_fix, q=0.0, kind="call", seed=0, control=False):
    """Arithmetic-average Asian option by Monte Carlo; control=True uses the geometric Asian as control variate."""
    _validate(S, K, T, sigma)
    w = _kind(kind)
    rng = np.random.default_rng(seed)
    dt = T / n_fix
    z = rng.standard_normal((n_paths, n_fix))
    logs = np.log(S) + np.cumsum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1)
    disc = np.exp(-r * T)
    x = disc * np.maximum(w * (np.exp(logs).mean(axis=1) - K), 0.0)
    if control:
        y = disc * np.maximum(w * (np.exp(logs.mean(axis=1)) - K), 0.0)
        beta = np.cov(x, y)[0, 1] / np.var(y, ddof=1)
        x = x - beta * (y - geometric_asian_price(S, K, T, r, sigma, n_fix, q, kind))
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n_paths))
