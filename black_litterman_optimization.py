import numpy as np
import pandas as pd
from scipy.optimize import minimize

# =========================
# Inputs
# =========================
assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]

# Annual arithmetic returns (as decimals) - Black-Litterman Posterior
R = np.array([0.1070, 0.2696, 0.2507, 0.1781])

# Risk-free rate (annual, as decimal)
rf = 0.074

# Excess returns vector μ
mu = R - rf

# Risk aversion λ
lam = 5.5986

# Covariance matrix Σ (annualized) for the 4 assets (excluding TRP)
Sigma = np.array(
    [
        [0.018770, 0.006090, 0.004896, 0.007094],
        [0.006090, 0.048386, 0.017772, 0.009265],
        [0.004896, 0.017772, 0.073860, 0.013709],
        [0.007094, 0.009265, 0.013709, 0.064843],
    ]
)

max_w = 0.40

# =========================
# 1) Closed-form MV weights: w = (1/λ) Σ^{-1} μ
# =========================
Sigma_inv = np.linalg.inv(Sigma)
w_mv_raw = (1.0 / lam) * (Sigma_inv @ mu)

# The MV closed-form solution is not guaranteed to sum to 1.
# If you want a fully-invested portfolio, one common practical step is to normalize:
w_mv_norm = w_mv_raw / np.sum(w_mv_raw)


# =========================
# Helper: portfolio stats
# =========================
def port_return(w):
    return float(w @ R)


def port_vol(w):
    return float(np.sqrt(w @ Sigma @ w))


def sharpe(w):
    v = port_vol(w)
    return (port_return(w) - rf) / v if v > 0 else -np.inf


# =========================
# 2) Constrained "closest MV" portfolio (projection)
#    Minimize distance to the closed-form weights subject to:
#    sum(w)=1, 0<=w<=0.40
# =========================
def objective_projection(w):
    # minimize squared distance to normalized MV solution
    d = w - w_mv_norm
    return float(d @ d)


constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
bounds = [(0.0, max_w) for _ in assets]
w0 = np.ones(len(assets)) / len(assets)

res_proj = minimize(
    objective_projection,
    w0,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"maxiter": 2000, "disp": False},
)

w_proj = res_proj.x if res_proj.success else None


# =========================
# 3) Constrained max Sharpe (what people usually mean by "optimal")
#    max Sharpe subject to the same constraints
# =========================
def neg_sharpe(w):
    return -sharpe(w)


res_sh = minimize(
    neg_sharpe,
    w0,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"maxiter": 2000, "disp": False},
)

w_sh = res_sh.x if res_sh.success else None


# =========================
# Report
# =========================
def table(weights, name):
    df = pd.DataFrame({"asset": assets, "weight": weights})
    df["weight_%"] = df["weight"] * 100
    df.loc["sum"] = ["SUM", df["weight"].sum(), df["weight_%"].sum()]
    print("\n" + name)
    print(df.to_string(index=True, float_format=lambda x: f"{x:0.6f}"))


print("Inputs")
print("Assets:", assets)
print("lambda:", lam)
print("rf:", rf)
print("R:", R)
print("mu=R-rf:", mu)

table(
    w_mv_raw,
    "1) Closed-form MV weights (raw): w = (1/λ) Σ^{-1} μ  (not necessarily sum=1)",
)
table(
    w_mv_norm,
    "1b) Closed-form MV weights normalized to sum to 1 (still unconstrained wrt max 40% / no-short)",
)

print("\nStats for normalized MV weights:")
print("  Return:", port_return(w_mv_norm))
print("  Vol:", port_vol(w_mv_norm))
print("  Sharpe:", sharpe(w_mv_norm))

if w_proj is not None:
    table(w_proj, "2) Constrained projection of MV weights (sum=1, 0<=w<=40%)")
    print("\nStats for constrained-projection weights:")
    print("  Return:", port_return(w_proj))
    print("  Vol:", port_vol(w_proj))
    print("  Sharpe:", sharpe(w_proj))
else:
    print("\n2) Constrained projection failed:", res_proj.message)

if w_sh is not None:
    table(w_sh, "3) Constrained max-Sharpe weights (sum=1, 0<=w<=40%)")
    print("\nStats for max-Sharpe weights:")
    print("  Return:", port_return(w_sh))
    print("  Vol:", port_vol(w_sh))
    print("  Sharpe:", sharpe(w_sh))
else:
    print("\n3) Constrained max-Sharpe failed:", res_sh.message)
