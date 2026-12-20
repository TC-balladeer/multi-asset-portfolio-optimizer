# Multi-Asset Portfolio Optimizer
**Taha Chouk | Quantitative Finance Lab - Project 04**

A Python, NumPy and Matplotlib comparison of four long-only allocation methods using historical FX prices. It tests out-of-sample portfolio construction rather than fitting and scoring weights on the same observations.

![Out-of-sample backtest](results/backtest.svg)

## Reproduce

    py -3.12 -m pip install -r requirements.txt
    py -3.12 -m unittest -v
    py -3.12 run.py

On macOS/Linux, replace py -3.12 with python3. The included CSV makes it reproducible offline.

## Data

Federal Reserve H.10 daily EUR/USD, GBP/USD and JPY/USD indicative exchange rates, obtained via FRED, 2024-2025. Of 523 weekday records, 501 have complete quotes; this produces 500 matched simple returns. Invert JPY per USD before calculating returns. See [source details](data/SOURCES.md). This is an FX allocation case study; the assets are not stocks or bonds. The portfolios and trading frictions are hypothetical, not an actual investment account.

## Method

- All portfolios are long-only and fully invested; weights sum to one.
- The first available observation of each 2025 month is rebalanced using exclusively the preceding 240 matched daily observations. Within the month, holdings drift with realized FX returns. Initial portfolio establishment has no transaction charge; later rebalances pay 5 bp per unit of one-way turnover (half the sum of absolute changes in weights).
- Equal weight: one-third each at rebalance.
- Risk parity: cyclic coordinate descent seeks equal contributions to portfolio variance.
- Black-Litterman: equal-weight prior, delta=3, tau=.05; one illustrative annual view that EUR exceeds GBP by 1 percentage point. View uncertainty equals tau times its prior variance. Optimize quadratic utility over a 2-percentage-point simplex grid.
- Mean-CVaR: same grid; maximize annualized historical mean minus three times daily 95% historical expected shortfall scaled by square root of 252. Scaling is a comparative penalty, not a directly estimated annual ES. Use a fractional tail observation when necessary.
- Annualized volatility is daily sample standard deviation times square root of 252. Drawdown uses the initial and subsequent peak wealth. No cash interest, currency carry, spreads other than the explicit cost proxy, taxes or short selling.

## Actual 2025 out-of-sample results

| Allocation | Net return | Annualized volatility | Max drawdown | Daily ES 95% | Total one-way turnover |
|---|---:|---:|---:|---:|---:|
| Equal weight | 6.97% | 7.23% | -5.22% | 0.91% | 4.14% |
| Risk parity | 7.33% | 7.16% | -5.00% | 0.89% | 8.85% |
| Black-Litterman | 9.25% | 7.59% | -4.26% | 0.95% | 7.07% |
| Mean-CVaR | 9.48% | 7.08% | -3.55% | 0.90% | 102.52% |

250 observations per strategy; 12 monthly reallocations including initial establishment. Mean-CVaR recorded the highest net return and smallest realized drawdown in this particular historical sample, but required substantially greater turnover. Risk parity had the smallest observed daily ES. This is a retrospective case study, not evidence that these weights or approaches will outperform in future periods. The Black-Litterman view is deliberately assumed, not estimated from current market expectations.

## Outputs

- 'results/summary.csv': summary metrics; 'results/backtest.csv': daily net returns and wealth; 'results/monthly_weights.csv': rebalancing weights.
- 'results/backtest.svg': generated Matplotlib figure.
- 'test_optimizer.py': ten checks, including risk-budget equality, Black-Litterman update, fractional ES, true FX inversion, no look-ahead on first rebalancing, and transaction/drawdown calculation.

## Limitations

Only three correlated currencies against a single base currency; approximately two years of prices and one out-of-sample year. The 2% grid approximates constrained optimization. Daily indicative quotes are not tradable bid/ask prices. The exercises are educational model comparisons, not investment recommendations. The methods have not been independently validated.

