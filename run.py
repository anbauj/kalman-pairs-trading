"""Run the whole study and rebuild the website.

    python run.py                       # default: EWA/EWC + 6 robustness pairs
    python run.py --y GLD --x GDX       # a different headline pair
    python run.py --refresh             # re-download prices instead of using the cache
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from kalman_pairs.data import load_prices  # noqa: E402
from kalman_pairs.pipeline import (METHODS, StudyConfig, cost_sensitivity,  # noqa: E402
                                   rebalance_comparison, run_pair, synthetic_study)
from kalman_pairs.report import (build_payload, robustness_row, write_site,  # noqa: E402
                                 write_tables)

ROBUSTNESS_PAIRS = [("GLD", "GDX"), ("KO", "PEP"), ("XOM", "CVX"),
                    ("HD", "LOW"), ("MA", "V"), ("EWU", "EWG")]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--y", default="EWA")
    ap.add_argument("--x", default="EWC")
    ap.add_argument("--start", default="2006-01-01")
    ap.add_argument("--end", default="2026-12-01")
    ap.add_argument("--train-end", default="2015-12-31")
    ap.add_argument("--entry", type=float, default=2.0)
    ap.add_argument("--exit", type=float, default=0.5)
    ap.add_argument("--cost-bps", type=float, default=5.0)
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    ap.add_argument("--repo-url", default="", help="GitHub repo URL shown on the site")
    a = ap.parse_args(argv)

    common = dict(start=a.start, end=a.end, train_end=a.train_end,
                  entry=a.entry, exit=a.exit, cost_bps=a.cost_bps)

    def study(y, x):
        cfg = StudyConfig(y=y, x=x, **common)
        prices = load_prices([y, x], a.start, a.end, ROOT / "data", refresh=a.refresh)
        return run_pair(cfg, prices)

    print(f"Headline pair {a.y}/{a.x} ...")
    main_res = study(a.y, a.x)
    costs = cost_sensitivity(main_res)
    rebal = rebalance_comparison(main_res)

    rows = [robustness_row(main_res)]
    for y, x in ROBUSTNESS_PAIRS:
        if {y, x} == {a.y, a.x}:
            continue
        print(f"Robustness pair {y}/{x} ...")
        rows.append(robustness_row(study(y, x)))

    print("Synthetic known-truth study ...")
    syn = synthetic_study()

    write_tables(main_res, costs, rows, ROOT / "results")
    site = write_site(build_payload(main_res, costs, rebal, rows, syn, a.repo_url), ROOT / "docs")

    pd.set_option("display.width", 160)
    cols = ["Sharpe", "GrossSharpe", "CAGR", "MaxDD", "Trades", "AvgHoldDays", "TurnoverPerYr"]
    d = main_res["diagnostics"]
    print(f"\n=== {a.y}/{a.x}  out-of-sample {d['test_start']} -> {d['test_end']} "
          f"(costs {a.cost_bps:g} bp one-way) ===")
    print(pd.DataFrame(main_res["metrics"]).T[cols].round(3).to_string())
    print(f"\nKalman fitted on training data: delta={d['kalman_delta']:.2e}, V_e={d['kalman_obs_var']:.2e}")
    print(f"Signal lookback {d['signal_lookback']}d | rolling window chosen {d['rolling_window']}d")
    print(f"Fixed-beta spread ADF p-value: train {d['static_spread_adf_train_p']:.3f} -> "
          f"test {d['static_spread_adf_test_p']:.3f}")
    rob = pd.DataFrame(rows).set_index("pair")
    print("\nOut-of-sample Sharpe by pair:")
    print(rob[[f"Sharpe|{m}" for m in METHODS]].rename(columns=lambda c: c.split("|")[1]).round(2).to_string())
    print(f"\nSynthetic beta-tracking RMSE: { {k: round(v, 3) for k, v in syn['beta_rmse'].items()} }")
    print(f"\nWrote {site} and results/*.csv")


if __name__ == "__main__":
    main()
