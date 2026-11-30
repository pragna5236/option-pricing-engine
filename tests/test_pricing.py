import numpy as np
import pytest

import pricing as P

S, K, T, r, sig = 100.0, 100.0, 1.0, 0.05, 0.2


def test_known_black_scholes_values():
    assert P.bs_price(S, K, T, r, sig) == pytest.approx(10.4506, abs=1e-4)
    assert P.bs_price(S, K, T, r, sig, kind="put") == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(q):
    c, p = P.bs_price(S, 95, T, r, sig, q), P.bs_price(S, 95, T, r, sig, q, "put")
    assert c - p == pytest.approx(S * np.exp(-q * T) - 95 * np.exp(-r * T), abs=1e-10)


def test_greeks_match_finite_differences():
    for kind in ("call", "put"):
        g, h = P.bs_greeks(S, K, T, r, sig, 0.02, kind), 1e-4
        f = lambda s=S, t=T, rr=r, v=sig: P.bs_price(s, K, t, rr, v, 0.02, kind)
        assert g["delta"] == pytest.approx((f(s=S + h) - f(s=S - h)) / (2 * h), abs=1e-6)
        assert g["gamma"] == pytest.approx((f(s=S + h) - 2 * f() + f(s=S - h)) / h**2, abs=1e-5)
        assert g["vega"] == pytest.approx((f(v=sig + h) - f(v=sig - h)) / (2 * h), abs=1e-5)
        assert g["rho"] == pytest.approx((f(rr=r + h) - f(rr=r - h)) / (2 * h), abs=1e-5)
        assert g["theta"] == pytest.approx(-(f(t=T + h) - f(t=T - h)) / (2 * h), abs=1e-5)


def test_implied_vol_round_trip_and_bounds():
    for kind in ("call", "put"):
        price = P.bs_price(S, 110, 0.5, r, 0.35, 0.01, kind)
        assert P.implied_vol(price, S, 110, 0.5, r, 0.01, kind) == pytest.approx(0.35, abs=1e-8)
    with pytest.raises(ValueError):
        P.implied_vol(0.0, S, 80, T, r)                 # below intrinsic value
    with pytest.raises(ValueError):
        P.implied_vol(S * 2, S, K, T, r)                # above the upper bound


def test_input_validation():
    with pytest.raises(ValueError):
        P.bs_price(-1, K, T, r, sig)
    with pytest.raises(ValueError):
        P.bs_price(S, K, T, r, sig, kind="straddle")
    assert P.bs_price(S, 90, 0, r, sig) == 10.0         # expiry: intrinsic value


def test_binomial_converges_to_black_scholes():
    errs = [abs(P.binomial_crr(S, K, T, r, sig, N) - P.bs_price(S, K, T, r, sig)) for N in (50, 500, 2000)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.01


def test_american_vs_european():
    eu = P.binomial_crr(S, 110, T, r, sig, 500, kind="put")
    am = P.binomial_crr(S, 110, T, r, sig, 500, kind="put", american=True)
    assert am > eu + 0.1 and am >= 10.0                 # early exercise premium, and at least intrinsic value
    # with no dividends an American call is never exercised early
    assert P.binomial_crr(S, K, T, r, sig, 500, american=True) == pytest.approx(P.binomial_crr(S, K, T, r, sig, 500), abs=1e-9)


@pytest.mark.parametrize("kw", [{}, {"antithetic": True}, {"control": True}, {"antithetic": True, "control": True}])
def test_monte_carlo_is_consistent_with_black_scholes(kw):
    price, se = P.mc_european(S, K, T, r, sig, 200_000, seed=7, **kw)
    assert abs(price - P.bs_price(S, K, T, r, sig)) < 4 * se


def test_variance_reduction_reduces_error():
    plain = P.mc_european(S, K, T, r, sig, 100_000, seed=3)[1]
    assert P.mc_european(S, K, T, r, sig, 100_000, seed=3, antithetic=True)[1] < plain
    assert P.mc_european(S, K, T, r, sig, 100_000, seed=3, control=True)[1] < plain


def test_geometric_asian_with_one_fixing_is_black_scholes():
    for kind in ("call", "put"):
        assert P.geometric_asian_price(S, 105, T, r, sig, 1, 0.01, kind) == pytest.approx(P.bs_price(S, 105, T, r, sig, 0.01, kind), abs=1e-10)


def test_geometric_asian_closed_form_matches_simulation():
    n_fix = 12
    rng = np.random.default_rng(1)
    z = rng.standard_normal((400_000, n_fix))
    logs = np.log(S) + np.cumsum((r - 0.5 * sig**2) * T / n_fix + sig * np.sqrt(T / n_fix) * z, axis=1)
    x = np.exp(-r * T) * np.maximum(np.exp(logs.mean(axis=1)) - K, 0)
    assert abs(x.mean() - P.geometric_asian_price(S, K, T, r, sig, n_fix)) < 4 * x.std() / np.sqrt(len(x))


def test_asian_control_variate_is_unbiased_and_much_tighter():
    plain, se_p = P.mc_asian_arithmetic(S, K, T, r, sig, 100_000, 50, seed=5)
    cv, se_c = P.mc_asian_arithmetic(S, K, T, r, sig, 100_000, 50, seed=5, control=True)
    assert abs(plain - cv) < 4 * se_p and se_c < 0.2 * se_p
    assert cv < P.bs_price(S, K, T, r, sig)             # averaging lowers the option value
