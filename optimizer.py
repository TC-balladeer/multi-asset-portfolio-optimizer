"""Long-only FX allocation, with explicit model assumptions and no future data."""
import csv
from datetime import date
import numpy as np

ASSETS = ("EUR", "GBP", "JPY")

def load_fx(path):
    dates, values = [], []
    with open(path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if not all(row[k] for k in ("DEXUSEU", "DEXUSUK", "DEXJPUS")):
                continue
            d = date.fromisoformat(row["date"])
            x = np.array([float(row[k]) for k in ("DEXUSEU", "DEXUSUK", "DEXJPUS")])
            if not np.all(np.isfinite(x)) or np.any(x <= 0):
                raise ValueError("Invalid FX value")
            if dates and d <= dates[-1]:
                raise ValueError("Dates must be strictly increasing")
            dates.append(d)
            values.append([x[0], x[1], 1 / x[2]])
    rates = np.asarray(values)
    return dates[1:], rates[1:] / rates[:-1] - 1

def simplex_grid(step=50):
    if step < 1:
        raise ValueError("step must be positive")
    return np.asarray([(a, b, step-a-b) for a in range(step+1)
                       for b in range(step-a+1)], dtype=float) / step

def fractional_es(losses, confidence=.95, axis=0):
    """Average of worst probability mass, fractional boundary observation."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    arr = np.moveaxis(np.asarray(losses), axis, 0)
    n = len(arr)
    if n == 0:
        raise ValueError("Empty loss sample")
    ordered = np.sort(arr, axis=0)[::-1]
    mass = n * (1-confidence)
    whole = int(mass)
    return (ordered[:whole].sum(axis=0) + (mass-whole)*ordered[whole]) / mass

def risk_parity(cov, tolerance=1e-10):
    cov = np.asarray(cov, float)
    if cov.shape != (3,3) or np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError("Positive definite 3x3 covariance required")
    x = np.ones(3) / np.sqrt(np.diag(cov))
    for _ in range(1000):
        old = x.copy()
        for i in range(3):
            off = cov[i] @ x - cov[i,i]*x[i]
            x[i] = 2/3 / (off + np.sqrt(off*off + 4*cov[i,i]/3))
        if np.max(np.abs(x-old)/(1+np.abs(old))) < tolerance:
            return x/x.sum()
    raise RuntimeError("Risk parity did not converge")

def black_litterman(cov, benchmark=None, risk_aversion=3., tau=.05, view=.01):
    """Illustrative one-view model: EUR excess return over GBP = 1% annual."""
    benchmark = np.ones(3)/3 if benchmark is None else np.asarray(benchmark)
    pi = risk_aversion * cov @ benchmark
    P = np.asarray([[1.,-1.,0.]])
    uncertainty = P @ (tau*cov) @ P.T
    innovation = np.asarray([view]) - P @ pi
    return pi + tau*cov @ P.T @ np.linalg.solve(uncertainty*2, innovation)

def allocations(sample, grid):
    annual_cov = np.cov(sample, rowvar=False) * 252
    annual_mean = sample.mean(axis=0)*252
    bl = black_litterman(annual_cov)
    utility = grid @ bl - 1.5*np.einsum("ij,jk,ik->i",grid,annual_cov,grid)
    # Mean-CVaR: maximize annual mean less 3 times annualized tail risk proxy.
    # Square-root scaling is a comparison convention, not a measured annual ES.
    es = fractional_es(-(sample @ grid.T))
    score = grid @ annual_mean - 3*np.sqrt(252)*es
    return {"Equal weight": np.ones(3)/3,
            "Risk parity": risk_parity(annual_cov),
            "Black-Litterman": grid[np.argmax(utility)],
            "Mean-CVaR": grid[np.argmax(score)]}

def backtest(dates, returns, window=240, cost_bps=5., year=2025):
    """At first observation of each month, fit using preceding window only."""
    if window < 3 or cost_bps < 0:
        raise ValueError("Invalid lookback or costs")
    grid = simplex_grid()
    holdings, values, records, weights = {}, {}, [], []
    previous_month = None
    for i, d in enumerate(dates):
        if i < window or d.year != year:
            continue
        month = (d.year,d.month)
        rebalance = month != previous_month
        if rebalance:
            targets = allocations(returns[i-window:i], grid)
        for name, target in (targets.items() if rebalance else holdings.items()):
            if name not in holdings:
                holdings[name], values[name] = target.copy(), 1.
            turnover = abs(target-holdings[name]).sum()/2 if rebalance else 0.
            w = target.copy() if rebalance else holdings[name].copy()
            cost = turnover*cost_bps/10000
            gross = 1 + np.dot(w,returns[i])
            net = (1-cost)*gross - 1
            values[name] *= 1+net
            holdings[name] = w*(1+returns[i])/gross
            records.append((d.isoformat(),name,net,values[name],turnover))
            if rebalance:
                weights.append((d.isoformat(),name,*w,turnover))
        previous_month = month
    return records, weights

def summarize(records):
    output=[]
    for name in dict.fromkeys(r[1] for r in records):
        arr = np.array([r[2:] for r in records if r[1]==name])
        daily, wealth, turnover = arr.T
        peak = np.maximum.accumulate(np.r_[1.,wealth])
        output.append((name,len(daily),wealth[-1]-1,daily.std(ddof=1)*np.sqrt(252),
                       np.min(np.r_[1.,wealth]/peak-1),fractional_es(-daily),
                       turnover.sum()))
    return output
