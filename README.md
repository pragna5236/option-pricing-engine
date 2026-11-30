# Option Pricing Engine

`pricing.py` implements, in one small library:

- Black-Scholes prices, Greeks (delta, gamma, vega, theta, rho) and implied volatility (Brent), with a continuous dividend yield
- Cox-Ross-Rubinstein binomial trees, European and American
- Monte Carlo with antithetic variates and a control variate, and an arithmetic Asian option controlled by its closed-form geometric counterpart

`python run_experiments.py` regenerates everything in `results/` (CSV tables and `convergence.png`) in about 20 seconds with fixed seeds. The unit tests are in `tests/test_pricing.py` (`pip install -r requirements.txt && pytest -q`).

Validation used: put-call parity, known values (call 10.4506, put 5.5735 for S=K=100, T=1, r=5%, sigma=20%), Greeks against central finite differences, a one-fixing geometric Asian equalling Black-Scholes, Monte Carlo within four standard errors of exact prices, and the American call equalling the European call without dividends.

Limitations: constant volatility and rates (no smile or stochastic volatility); variance-reduction factors measure statistical efficiency per draw, not run time.
