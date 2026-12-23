# Kalman-Filter Hedge Ratios for Pairs Trading

> **Independent personal project.** Built on my own initiative as a student. It was not commissioned by, done for, affiliated with or endorsed by any company or organisation named here. Company data is from public sources or is synthetic.

![tests](https://github.com/anbauj/kalman-pairs-trading/actions/workflows/tests.yml/badge.svg)

**Live report:** https://anbauj.github.io/kalman-pairs-trading/ ·
**Full write-up (PDF, 21 pages):** [report/Kalman_Pairs_Trading_Report.pdf](report/Kalman_Pairs_Trading_Report.pdf)

<!-- hero -->
<img src="docs/hero.png" alt="Out-of-sample equity: static OLS vs rolling OLS vs Kalman hedge ratios, same entry/exit rules" width="760">

*Out-of-sample equity: static OLS vs rolling OLS vs Kalman hedge ratios, same entry/exit rules.*

A controlled, out-of-sample study of one question: **does replacing the fixed (OLS) hedge ratio in a
pairs trade with a Kalman-filtered, time-varying hedge ratio actually help — after costs, on data the
model has never seen, and on more than one pair?**

## Results at a glance

Headline pair **EWA / EWC** (iShares Australia vs Canada). Trained 2006–2015, tested **Jan 2016 → Nov 2026**,
5 bp one-way costs, identical signal and rules for every method.

| Out-of-sample (net) | Static OLS | Rolling OLS (250d) | **Kalman** |
|---|---:|---:|---:|
| Sharpe | 0.33 | 0.45 | **0.71** |
| Sharpe excl. Feb–Apr 2020 | 0.41 | 0.39 | **0.57** |
| CAGR | 1.2% | 1.9% | **2.8%** |
| Max drawdown | −7.8% | −7.4% | **−5.7%** |
| Trades / avg hold | 60 / 20d | 58 / 17d | 61 / 17d |

Across **seven pairs** (EWA/EWC, GLD/GDX, KO/PEP, XOM/CVX, HD/LOW, MA/V, EWU/EWG), mean out-of-sample
Sharpe: Static 0.07 · Rolling 0.14 · Kalman 0.16. Kalman was best on 2 pairs, Rolling OLS on 4, Static on 1.

On a **synthetic pair with a known, drifting hedge ratio**, the Kalman estimate tracks the truth with an RMSE
of **0.04** vs 1.27 (fixed) and 1.89 (rolling OLS).

### What I conclude

1. **Fixed hedge ratios break.** The EWA/EWC fixed-hedge spread was stationary in training (ADF p = 0.04)
   and not out of sample (p = 0.96); its half-life went from 53 to ~1,300 days.
2. **Kalman is the best estimator of a moving hedge ratio**, and on the headline pair the best strategy —
   but part of that edge comes from one event (the March 2020 dislocation), and the cross-pair advantage is small.
3. **Pair selection matters more than hedge estimation.** No hedge-ratio method rescues a pair that isn't
   cointegrated (most of these pairs have Engle-Granger p > 0.3).
4. **The textbook Kalman signal is a trap** (see *Lessons*).

## How it works — plain English

**Pairs trading.** Two assets that move together (Australia and Canada are both commodity-heavy economies)
occasionally drift apart. Buy the cheap one, short the expensive one, wait for them to converge.

**The hedge ratio β.** "How many dollars of X to short per dollar of Y" so the position is neutral to their
common movement. It comes from a regression: `log Y = β · log X + α`. The classic approach estimates β once
and keeps it forever. But economies, sectors and index compositions change, so the true β drifts — and a
stale β turns a market-neutral spread into an accidental directional bet.

**The Kalman filter** treats β (and α) as hidden quantities that wander slowly, and each day's price as a
noisy measurement of them. Every day it:

1. **Predicts** today's price of Y from yesterday's β, α and today's X.
2. **Measures the surprise** `e = actual − predicted`.
3. **Updates** β and α by a fraction of the surprise — the *Kalman gain*. If its current belief is uncertain
   it moves a lot; if confident, a little.

Two numbers govern it: **δ** (how fast β is allowed to drift) and **Vₑ** (how noisy prices are around the
relationship). They're fitted by **maximum likelihood on the training data only**. With δ → 0 the filter
collapses to ordinary least squares, so the fixed hedge is a special case.

```
log y_t = β_t · log x_t + α_t + v_t,      v_t ~ N(0, Vₑ)
[β_t, α_t] = [β_{t−1}, α_{t−1}] + w_t,     w_t ~ N(0, δ/(1−δ)·I)
```

**The signal** (identical for all three methods — *only β differs*): each day take today's hedged
portfolio `P = log y − β_t · log x`, and z-score today's value against that same portfolio's last *L* days
(*L* = the spread's half-life measured in training). Short when z > 2, long when z < −2, exit inside ±0.5.

**Execution & costs.** Positions are sized to $1 gross, decided at today's close, earning tomorrow's return.
Every change in weights pays 5 bp — including the small daily hedge adjustments a moving β requires.

## Experimental protocol (why the comparison is fair)

| Choice | How it's made | Uses test data? |
|---|---|---|
| Fixed β, α | OLS on training window | No |
| Rolling window | best training Sharpe from {60, 120, 250, 500} days | No |
| Kalman δ, Vₑ | maximum likelihood on training window | No |
| Signal lookback *L* | half-life of the training spread | No |
| Entry/exit/costs | set in advance, same for all | No |

The rolling baseline is tuned on *trading performance* while Kalman is tuned on a *statistical*
criterion — a deliberate head start for the baseline. Unit tests enforce causality: perturbing future
prices must not change any past estimate, signal, or fitted parameter.

## Lessons

- **The textbook Kalman signal is a trap.** Many tutorials trade the filter's own forecast error `e_t/√Q_t`.
  Here that scores Sharpe 0.80 — but with an average hold of 1.4 days and only 18 trades in 11 years. The
  random-walk intercept α absorbs the spread, so the "signal" is one-day noise. Using the filter for β only
  and z-scoring the hedged portfolio fixes this (17-day holds, 61 trades).
- **Max-likelihood ≠ max-Sharpe.** Parameters fitted to forecast well are not tuned to trade well. That's
  the point: it keeps the test honest.
- **I also tried a 3-state model** (β, α plus an explicit mean-reverting spread). Its parameters were poorly
  identified on these pairs (fitted half-lives of 200–700 days), so it isn't used.
- **Daily hedge rebalancing is cheap here**: freezing β at trade entry changes nothing (Sharpe 0.71 both ways).

## Limitations & next steps

- Pairs are well-known textbook pairs chosen with hindsight (selection bias). Next: systematic pair selection
  from a sector universe with rolling cointegration tests.
- One train/test split. Next: walk-forward re-fitting of δ, Vₑ every year.
- Close-to-close fills with a flat cost; no short-borrow fees, market impact, or intraday stops.
- Educational research — **not investment advice**.

## Project layout

```
kalman-pairs-trading/
├── run.py                      # runs everything, prints results, rebuilds the website
├── src/kalman_pairs/
│   ├── kalman.py               # the Kalman filter + maximum-likelihood fit   ← start here
│   ├── hedge.py                # static & rolling OLS, and the shared z-score
│   ├── signals.py              # entry/exit rules
│   ├── backtest.py             # weights, next-day returns, transaction costs
│   ├── metrics.py              # Sharpe, drawdown, turnover...
│   ├── stats.py                # cointegration, ADF, half-life
│   ├── pipeline.py             # the experiment protocol
│   ├── data.py                 # Yahoo Finance download/cache + synthetic pair
│   ├── report.py               # writes results/ and docs/index.html
│   └── site_template.html      # the web page (Plotly charts, KaTeX maths)
├── tests/                      # 18 tests: maths, causality, costs, protocol
├── results/                    # CSV/JSON outputs of the last run
└── docs/index.html             # the generated website (served by GitHub Pages)
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest                  # 18 tests
python run.py                     # full study + rebuild docs/index.html
python run.py --y GLD --x GDX     # try another headline pair
```

Then open `docs/index.html`, or `python -m http.server -d docs` and visit http://localhost:8000.

## References

- E. Chan, *Algorithmic Trading: Winning Strategies and Their Rationale* (2013), ch. 3 — Kalman filter hedge ratios.
- R. Kalman, "A New Approach to Linear Filtering and Prediction Problems" (1960).
- Engle & Granger, "Co-integration and Error Correction" (1987).
- Durbin & Koopman, *Time Series Analysis by State Space Methods* (2012).
