"""Compare the train tool's holdout portfolios with P123's Portfolio download.

P123: AI Factor > Validation > Results, download the portfolio returns (columns Period,
Universe Ret, Benchmark Ret, Ret1, Cnt1, Turn1, ...). Its returns are after slippage, and its
Universe Ret is the stock-weighted average of the buckets' net returns.

The local side uses the saved holdout predictions of every run (output_dir/predictions/),
bucketed the same way (bucket count taken from the download), on the weeks both cover.

    python -m train_tool.compare_p123 --config models/canada/train_config.json \\
        --perf data/can_smcap_perf.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from typing import Dict, List

import numpy as np
import pandas as pd

from . import metrics
from .config import load_config


def read_perf(path: str):
    """P123 Portfolio download -> n, net, turn, cnt (date x bucket, decimals), universe."""
    p = pd.read_csv(path, parse_dates=["Period"]).set_index("Period").sort_index()
    n = max(int(m.group(1)) for c in p.columns if (m := re.fullmatch(r"Ret(\d+)", c)))
    buckets = range(1, n + 1)
    net = pd.DataFrame({b: p[f"Ret{b}"] / 100 for b in buckets})
    cnt = pd.DataFrame({b: p[f"Cnt{b}"] for b in buckets}).astype(float)
    turn = pd.DataFrame({b: p[f"Turn{b}"] / 100 for b in buckets})
    turn.iloc[0] = np.nan  # the first week is the initial purchase (P123 shows 0)
    return n, net, turn, cnt, p["Universe Ret"] / 100


def local_buckets(pred: pd.DataFrame, n: int, slippage_pct: float):
    d = pred.assign(q=metrics.assign_quantiles(pred, n))
    net, turn, cnt = metrics.bucket_returns(d, n, slippage_pct)
    return net, turn, cnt, metrics.universe_return(net, cnt)


def group_return(net: pd.DataFrame, cnt: pd.DataFrame, buckets: List[int]) -> pd.Series:
    return (net[buckets] * cnt[buckets]).sum(axis=1, min_count=1) / cnt[buckets].sum(axis=1).replace(0, np.nan)


def summarize(net, turn, cnt, univ, n: int, ppy: float) -> Dict[str, object]:
    avg = lambda w: metrics._annualize(w, ppy)[0]  # noqa: E731
    tenths = [list(g) for g in np.array_split(np.arange(1, n + 1), min(10, n))]
    top, bottom = group_return(net, cnt, tenths[-1]), group_return(net, cnt, tenths[0])
    rows = {
        "Stocks/week": cnt.sum(axis=1).mean(),
        "Universe Avg%": avg(univ),
        f"High Avg% (bucket {n})": avg(net[n]),
        "Low Avg% (bucket 1)": avg(net[1]),
        "H-L Avg%": avg(net[n] - net[1]),
        f"Top tenth Avg% (buckets {tenths[-1][0]}-{n})": avg(top),
        f"Bottom tenth Avg% (buckets 1-{tenths[0][-1]})": avg(bottom),
        "High Turn%": turn[n].mean() * ppy * 100,
        "Low Turn%": turn[1].mean() * ppy * 100,
    }
    return {"rows": rows, "tenths": [avg(group_return(net, cnt, t)) for t in tenths], "top": top, "univ": univ}


def _table(columns: Dict[str, Dict[str, object]]) -> str:
    labels = list(next(iter(columns.values()))["rows"])
    width = max(len(l) for l in labels) + 2
    head = "".ljust(width) + "".join(f"{c:>12}" for c in columns)
    lines = [head, "-" * len(head)]
    for l in labels:
        lines.append(l.ljust(width) + "".join(f"{s['rows'][l]:>12.1f}" for s in columns.values()))
    n_t = len(next(iter(columns.values()))["tenths"])
    lines.append(f"Avg% by tenth of the buckets (1 = lowest predictions, {n_t} = highest):")
    for c, s in columns.items():
        lines.append(f"  {c:<10}" + "".join(f"{v:>8.1f}" for v in s["tenths"]))
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="The train tool config of the local run")
    ap.add_argument("--perf", required=True, help="P123 Portfolio download (CSV)")
    ap.add_argument("--predictions", help="Folder of saved predictions (default: <output_dir>/predictions)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    n, p_net, p_turn, p_cnt, p_univ = read_perf(args.perf)
    folder = args.predictions or os.path.join(cfg.output_dir, "predictions")
    files = sorted(glob.glob(os.path.join(folder, "*.csv*")))
    if not files:
        raise SystemExit(f"No saved predictions in {folder}: run the train tool first")
    preds = {}
    for f in files:
        pred = pd.read_csv(f, parse_dates=[metrics.DATE])
        if metrics.R not in pred.columns or pred[metrics.R].isna().all():
            raise SystemExit(f"{f} has no returns: set returns_col in the config and rerun the train tool")
        preds[os.path.basename(f).split(".csv")[0]] = pred

    weeks = p_net.index
    for pred in preds.values():
        weeks = weeks.intersection(pd.DatetimeIndex(pred[metrics.DATE].unique()))
    if len(weeks) < 10:
        raise SystemExit(f"Only {len(weeks)} weeks in common between {args.perf} and {folder}")
    ppy = metrics.periods_per_year(weeks)
    print(f"P123 download: {args.perf}, {n} buckets, {len(p_net)} weeks {p_net.index[0]:%Y-%m-%d} to "
          f"{p_net.index[-1]:%Y-%m-%d}")
    print(f"Local: {len(preds)} saved run(s) in {folder}, slippage {cfg.slippage_pct}%; {len(weeks)} weeks in common")

    cols = {"P123": summarize(p_net.loc[weeks], p_turn.loc[weeks], p_cnt.loc[weeks], p_univ.loc[weeks], n, ppy)}
    models: Dict[str, List[str]] = {}
    for k, (name, pred) in enumerate(preds.items(), 1):
        net, turn, cnt, univ = local_buckets(pred[pred[metrics.DATE].isin(weeks)], n, cfg.slippage_pct)
        label = f"local {k}"
        cols[label] = summarize(net, turn, cnt, univ, n, ppy)
        models.setdefault(name.split("__run")[0], []).append(label)
    print()
    for m, labels in models.items():
        print(f"local {', '.join(l.split()[1] for l in labels)} = {m}")
    print(_table(cols))

    p, local = cols["P123"], [cols[l] for l in cols if l != "P123"]
    gap = np.mean([s["rows"]["Stocks/week"] for s in local]) - p["rows"]["Stocks/week"]
    corr = np.mean([np.corrcoef(p["univ"], s["univ"].reindex(weeks))[0, 1] for s in local])
    print(f"\nWeekly universe return: correlation with P123 {corr:.4f} (1.0000 = same stocks and returns)")
    if abs(gap) > 0.02 * p["rows"]["Stocks/week"]:
        print(f"WARNING: the local holdout has {abs(gap):.1f} {'more' if gap > 0 else 'fewer'} stocks per week "
              "than P123's, so the two validations don't use the same rows. Check that the dataset matches "
              "the AI Factor (universe, period, features, NA handling) and that max_na_pct matches its "
              "setting.")
    print("Top tenth, P123 minus local (paired by week):")
    for c, s in zip([c for c in cols if c != "P123"], local):
        d = (p["top"] - s["top"].reindex(weeks)).dropna()
        t = d.mean() / d.std() * np.sqrt(len(d)) if d.std() > 0 else float("nan")
        print(f"  {c}: {d.mean() * 100:+.3f}% per week (about {d.mean() * ppy * 100:+.0f} points a year), t = {t:.1f}")
    print("|t| above 2 means the gap is unlikely to be chance from these weeks; the seeds' spread "
          "shows the local model's own run-to-run noise.")


if __name__ == "__main__":
    main()
