"""Write results to disk and render the static website (docs/index.html).

The page is fully static - one HTML file with the data embedded as JSON and
Plotly loaded from a CDN - so GitHub Pages can serve it over https as-is.
"""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import drawdown
from .pipeline import METHODS

TEMPLATE = Path(__file__).with_name("site_template.html")


def _clean(v, nd=5):
    """JSON-safe: NaN/inf -> None, numpy -> python, floats to `nd` significant digits.

    Significant (not decimal) digits, so tiny parameters like delta=7.6e-6 survive.
    """
    if isinstance(v, dict):
        return {str(k): _clean(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x, nd) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if not math.isfinite(f) else float(f"{f:.{nd}g}")
    return v


def _series(s: pd.Series, nd=5):
    return [_clean(v, nd) for v in s.to_numpy()]


def _dates(idx):
    return [d.strftime("%Y-%m-%d") for d in idx]


def build_payload(main: dict, costs: pd.DataFrame, rebalance: dict,
                  robustness: list[dict], synthetic: dict, repo_url: str = "") -> dict:
    test_start = pd.Timestamp(main["diagnostics"]["test_start"])
    betas = pd.DataFrame(main["betas"])
    equity = pd.DataFrame({m: (1 + main["tests"][m]["net"]).cumprod() for m in METHODS})
    dd = pd.DataFrame({m: drawdown(main["tests"][m]["net"]) for m in METHODS})
    z = main["zscores"]["Kalman"].loc[test_start:]
    syn_b = pd.DataFrame({**synthetic["betas"], "Truth": synthetic["true_beta"]})

    return _clean({
        "generated": date.today().isoformat(),
        "repo_url": repo_url,
        "config": main["config"],
        "diagnostics": main["diagnostics"],
        "metrics": main["metrics"],
        "train_metrics": main["train_metrics"],
        "ablation": main["ablation"],
        "ex_stress": main["ex_stress"],
        "rebalance": rebalance,
        "costs": {"bps": [int(c) for c in costs.index],
                  **{m: _series(costs[m], 3) for m in METHODS}},
        "beta": {"dates": _dates(betas.index), **{m: _series(betas[m], 4) for m in METHODS}},
        "equity": {"dates": _dates(equity.index), **{m: _series(equity[m], 5) for m in METHODS}},
        "drawdown": {"dates": _dates(dd.index), **{m: _series(dd[m], 5) for m in METHODS}},
        "z": {"dates": _dates(z.index), "Kalman": _series(z, 3)},
        "synthetic": {"dates": _dates(syn_b.index),
                      **{c: _series(syn_b[c], 4) for c in syn_b.columns},
                      "rmse": synthetic["beta_rmse"],
                      "train_end": synthetic["train_end"],
                      "break_date": synthetic["break_date"]},
        "robustness": robustness,
    })


def robustness_row(res: dict) -> dict:
    d, m = res["diagnostics"], res["metrics"]
    return {
        "pair": res["config"]["label"],
        "eg_pvalue": d["eg_pvalue"],
        "adf_test_p": d["static_spread_adf_test_p"],
        "lookback": d["signal_lookback"],
        "rolling_window": d["rolling_window"],
        **{f"SharpeExStress|{meth}": res["ex_stress"].get(meth, {}).get("Sharpe")
           for meth in METHODS},
        **{f"{k}|{meth}": m[meth][k] for meth in METHODS
           for k in ("Sharpe", "CAGR", "MaxDD", "Trades")},
    }


def write_site(payload: dict, out_dir: str | Path = "docs") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    html = TEMPLATE.read_text(encoding="utf-8")
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("/*__DATA__*/null", blob)
    path = out / "index.html"
    path.write_text(html, encoding="utf-8")
    (out / ".nojekyll").write_text("")
    return path


def write_tables(main: dict, costs: pd.DataFrame, robustness: list[dict],
                 out_dir: str | Path = "results") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(main["metrics"]).T.to_csv(out / "metrics_test.csv")
    pd.DataFrame(main["train_metrics"]).T.to_csv(out / "metrics_train.csv")
    costs.to_csv(out / "cost_sensitivity.csv")
    pd.DataFrame(robustness).to_csv(out / "robustness.csv", index=False)
    (out / "diagnostics.json").write_text(json.dumps(_clean(main["diagnostics"]), indent=2))
