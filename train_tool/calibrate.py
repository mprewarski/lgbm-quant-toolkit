"""Recover the percent scale of a normalized weekly-return column (e.g. Future%Chg(5)).

P123 normalizes the column like any feature. MinMax and Z-score are straight-line rescales,
value = zero + per_pct * return%, so fitting the column against the real return of a few
stocks gives the numbers that turn it back into percent:

- Dataset scope: one zero / per_pct for the whole file (`returns_zero`, `returns_per_pct` in
  the config). Two stocks are enough; R2 should be about 0.9999.
- Date scope: every date has its own zero / per_pct (MinMax uses that week's trimmed min and
  max, Z-score that week's mean and std), so a single fit can't recover the returns (R2 well
  below 0.99). The tool then fits each date separately from the reference stocks present on
  it and writes a per-date table (`returns_calibration_path` in the config). Each date needs
  at least 2 reference stocks, so give 5-8 stocks that stay in the universe for most of the
  period; the tool reports dates left uncovered and suggests more IDs.

`--scope auto` (default) uses Dataset scope when every stock fits one line (R2 >= 0.99) and
Date scope otherwise.

P123 dataset dates are Saturdays. Fitted against real prices (R2 0.9999):
- Future%Chg(N): close of the next trading day to N trading days (bars) later.
- Future%Chg_D(N): counts weekdays, holidays included (FutureRel%Chg_D(190) leaves exactly
  38 weeks without a target). Close as of the Monday after the date to close as of N weekdays
  later; a holiday takes the previous trading day's close.
P123's weekly portfolios run from the first trading day after one Saturday to the first
trading day after the next. Both columns match that except in holiday weeks, where each is
one day off (in about 20% of weeks); the difference is random, not a bias.

Usage (fetches prices with the P123 API, 1 call per stock, cached in data/):
    python -m train_tool.calibrate --config models/sp500/train_config.json --uids 4737 5881
Add --write to store the result in the config.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import timedelta
from typing import List, Tuple

import numpy as np
import pandas as pd

from data_io import read_table

from .config import load_config

R2_MIN = 0.99  # below this, one straight line doesn't fit: not Dataset scope
OUTLIER = 0.03  # per-date residual (in column units) beyond which a reference point is dropped


def fetch_prices(uid: int, start: str, end: str, cache_dir: str) -> pd.DataFrame:
    path = os.path.join(cache_dir, f"calib_prices_{uid}.csv")
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=["dt"])
    from p123_client import get_client  # project-root module; uses the account's API credits

    with get_client() as client:
        prices = client.data_prices(str(uid), start, end, to_pandas=True)
    prices.to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["dt"])


def reference_points(values: pd.DataFrame, prices: pd.DataFrame, horizon: int, date_col: str,
                     col: str, weekdays: bool = False) -> pd.DataFrame:
    """One row per date: the stock's normalized value and its real return % over the same window."""
    prices = prices.sort_values("dt").reset_index(drop=True)
    close, days = prices["close"].to_numpy(), prices["dt"].to_numpy()
    dates = pd.to_datetime(values[date_col]).to_numpy()
    base = np.searchsorted(days, dates, side="right")  # next trading day
    if weekdays:
        # _D functions count weekdays and price each one at the last close on or before it
        # (a holiday takes the previous close): Monday after the date -> N weekdays later.
        d = dates.astype("datetime64[D]")
        tdays = days.astype("datetime64[D]")
        base = np.searchsorted(tdays, np.busday_offset(d, 0, roll="forward"), side="right") - 1
        end = np.searchsorted(tdays, np.busday_offset(d, horizon, roll="forward"), side="right") - 1
    else:
        end = base + horizon
    ok = (end < len(close)) & (base >= 0)
    return pd.DataFrame({
        "date": dates[ok],
        "value": values[col].to_numpy()[ok],
        "ret": (close[end[ok]] / close[base[ok]] - 1) * 100,
    })


def _line(ret: np.ndarray, val: np.ndarray) -> Tuple[float, float, float]:
    per_pct, zero = np.polyfit(ret, val, 1)
    resid = val - (zero + per_pct * ret)
    ss = np.sum((val - val.mean()) ** 2)
    return float(zero), float(per_pct), float(1 - np.sum(resid**2) / ss) if ss > 0 else float("nan")


def fit(values: pd.DataFrame, prices: pd.DataFrame, horizon: int, date_col: str, col: str,
        weekdays: bool = False) -> Tuple[float, float, float, int]:
    """Least-squares fit value = zero + per_pct * return% over all dates (Dataset scope).
    Returns zero, per_pct, R2, points."""
    pts = reference_points(values, prices, horizon, date_col, col, weekdays)
    zero, per_pct, r2 = _line(pts["ret"].to_numpy(), pts["value"].to_numpy())
    return zero, per_pct, r2, len(pts)


def value_step(col: pd.Series) -> float:
    """Rounding step of the downloaded values (P123 downloads round to 2 decimals)."""
    s = col.dropna().astype(str).str.split(".").str[1].fillna("")
    decimals = int(s.str.len().max()) if len(s) else 6
    return 10.0 ** -min(decimals, 6)


def fit_per_date(points: pd.DataFrame, step: float = 0.01, outlier: float = OUTLIER) -> pd.DataFrame:
    """Date scope: fit value = zero + per_pct * return% separately on each date.

    points: columns date, value, ret (one row per reference stock and date). A date needs 2
    reference stocks whose values differ by at least 10 rounding steps (closer values make
    the slope too uncertain). With 4+ stocks, the one point farthest off the line is dropped
    if it misses by more than `outlier` (a bad price). Dates that can't be fitted get NaN."""
    rows = []
    for date, g in points.groupby("date", sort=True):
        ret, val = g["ret"].to_numpy(float), g["value"].to_numpy(float)
        zero = per_pct = max_resid = np.nan
        dropped = 0
        while len(ret) >= 2 and np.ptp(val) >= 10 * step:
            per_pct, zero = np.polyfit(ret, val, 1)
            resid = np.abs(val - (zero + per_pct * ret))
            max_resid = resid.max() if len(ret) > 2 else np.nan  # 2 points always fit exactly
            if len(ret) >= 4 and resid.max() > outlier and not dropped:
                k = int(resid.argmax())
                ret, val = np.delete(ret, k), np.delete(val, k)
                dropped = 1
                zero = per_pct = max_resid = np.nan
                continue
            break
        if not per_pct > 0:  # unfitted, or a nonsense slope
            zero = per_pct = np.nan
        rows.append({"date": date, "returns_zero": zero, "returns_per_pct": per_pct,
                     "refs": len(ret), "max_resid": max_resid, "dropped": dropped})
    return pd.DataFrame(rows)


def _spans(dates: pd.Series) -> str:
    """Compact text for a sorted list of weekly dates: 2005-01-01..2005-03-26 (13), ..."""
    dates = pd.to_datetime(pd.Series(sorted(dates)))
    if dates.empty:
        return ""
    groups = (dates.diff() > pd.Timedelta(days=8)).cumsum()
    parts = [f"{g.iloc[0]:%Y-%m-%d}" + (f"..{g.iloc[-1]:%Y-%m-%d} ({len(g)})" if len(g) > 1 else "")
             for _, g in dates.groupby(groups)]
    return ", ".join(parts[:8]) + (f", ... ({len(parts)} spans)" if len(parts) > 8 else "")


def _write_config(path: str, updates: dict, remove: List[str]) -> None:
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    out = {}
    for k, v in raw.items():
        if k in remove or k in updates:
            continue
        out[k] = v
        if k == "returns_path" or (k == "returns_col" and "returns_path" not in raw):
            out.update(updates)  # keep the returns settings together
    out.update({k: v for k, v in updates.items() if k not in out})
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
        handle.write("\n")


def main(argv: List[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--uids", type=int, nargs="+", required=True,
                    help="P123 IDs of long-lived stocks: 1-3 for Dataset scope, 5-8 for Date scope")
    ap.add_argument("--scope", choices=["auto", "dataset", "date"], default="auto",
                    help="Normalization scope of the returns column (auto: detect from the fit)")
    ap.add_argument("--out", help="Date scope: per-date table to write "
                                  "(default: <returns file>_calib.csv next to the returns file)")
    ap.add_argument("--write", action="store_true",
                    help="Save the result in the config (returns_zero / returns_per_pct, or "
                         "returns_calibration_path for Date scope)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if not cfg.returns_col:
        raise SystemExit("Set returns_col in the config first")
    horizon = int(re.search(r"\((\d+)", cfg.returns_col).group(1)) if "(" in cfg.returns_col else 5
    weekdays = "_D(" in cfg.returns_col

    source = cfg.returns_path or cfg.data_path  # the file that holds returns_col
    df = read_table(source, columns=[cfg.date_col, cfg.id_col, cfg.returns_col])
    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col])
    col = df[cfg.returns_col].dropna()
    n_pinned = max((col == col.min()).sum(), (col == col.max()).sum())
    pinned = n_pinned / max(len(col), 1) * 100
    if pinned > 1 and n_pinned > 20:  # one stock at the extreme is normal; a pile-up is clipping
        print(f"WARNING: {pinned:.1f}% of {cfg.returns_col} values sit exactly at the column's min or "
              f"max ({col.min():g} / {col.max():g}): the download clipped outliers, so the biggest weekly "
              "moves are lost and portfolio returns will be wrong. Re-download the returns with outlier "
              "clipping off (MinMax).\n")
    # plain datetime arithmetic: pandas Timestamp - Timedelta warns under NumPy >= 2.3
    start = (df[cfg.date_col].min().date() - timedelta(days=10)).isoformat()
    end = (df[cfg.date_col].max().date() + timedelta(days=14)).isoformat()

    fits, points = [], []
    for uid in args.uids:
        vals = df[(df[cfg.id_col] == uid) & df[cfg.returns_col].notna()]
        if vals.empty:
            raise SystemExit(f"P123 ID {uid} not in {source}")
        prices = fetch_prices(uid, start, end, os.path.dirname(cfg.data_path) or ".")
        pts = reference_points(vals, prices, horizon, cfg.date_col, cfg.returns_col, weekdays)
        zero, per_pct, r2 = _line(pts["ret"].to_numpy(), pts["value"].to_numpy())
        fits.append((zero, per_pct, r2))
        points.append(pts.assign(uid=uid))
        print(f"P123 ID {uid}: zero={zero:.5f} per_pct={per_pct:.6f} R2={r2:.5f} ({len(pts)} weeks)")

    scope = args.scope
    if scope == "auto":
        # Date scope needs 2+ stocks per date; with one stock only the Dataset fit is possible
        scope = "dataset" if min(f[2] for f in fits) >= R2_MIN or len(args.uids) < 2 else "date"
        if scope == "date":
            print(f"\nR2 below {R2_MIN}: one line doesn't fit, so the column is normalized by date "
                  "(Date scope). Fitting each date separately.")

    if scope == "dataset":
        if min(f[2] for f in fits) < R2_MIN:
            print(f"  warning: R2 below {R2_MIN} - the column may not be Dataset-scope normalized "
                  "(if it's normalized by date, run with 5-8 --uids and --scope date)")
        zero, per_pct = (float(np.mean(v)) for v in list(zip(*fits))[:2])
        print(f'\n"returns_zero": {zero:.5f}, "returns_per_pct": {per_pct:.6f}')
        print(f"i.e. return % = (value - {zero:.4f}) / {per_pct:.5f}")
        if args.write:
            _write_config(args.config, {"returns_zero": round(zero, 5), "returns_per_pct": round(per_pct, 6)},
                          remove=["returns_calibration_path"])
            print(f"Saved to {args.config}")
        return

    # ---- Date scope
    if len(args.uids) < 2:
        raise SystemExit("Date scope needs at least 2 reference stocks per date: give 5-8 --uids")
    step = value_step(col)
    table = fit_per_date(pd.concat(points, ignore_index=True), step=step)
    needed = pd.Series(sorted(df.loc[df[cfg.returns_col].notna(), cfg.date_col].unique()))
    table = pd.DataFrame({"date": needed}).merge(table, on="date", how="left")
    table["refs"] = table["refs"].fillna(0).astype(int)
    table["dropped"] = table["dropped"].fillna(0).astype(int)
    fitted = table["returns_per_pct"].notna()

    print(f"\nPer-date fit: {fitted.sum()} of {len(table)} dates calibrated "
          f"(values rounded to {step:g}; reference stocks per date: median {int(table['refs'].median())})")
    checked = table["max_resid"].dropna()
    if len(checked):
        typical = float(checked.median())
        print(f"Residuals on the {len(checked)} dates with 3+ stocks: median {typical:.4f}, "
              f"95th pct {checked.quantile(0.95):.4f} (rounding alone gives up to ~{step / 2:g})")
        if typical > max(4 * step, 0.01):
            print("  WARNING: the points don't sit on one line per date, so this isn't a MinMax or "
                  "Z-score column (Rank normalization can't be turned back into returns). Re-download "
                  "the returns with MinMax.")
    else:
        print("  (no date has 3+ reference stocks, so the per-date fit can't be checked: add stocks)")
    if table["dropped"].sum():
        print(f"{int(table['dropped'].sum())} reference points dropped as off the line (bad prices?)")
    w = table.loc[fitted, "returns_per_pct"]
    print(f"per_pct by date: median {w.median():.5f} (min {w.min():.5f}, max {w.max():.5f}); "
          f"the return range one unit spans: median {1 / w.median():.1f}%")

    missing = table.loc[~fitted, "date"]
    if len(missing):
        print(f"\nNot calibrated ({len(missing)} dates; their returns become NaN and those weeks drop "
              f"out of the portfolio stats): {_spans(missing)}")
        have = df[df[cfg.returns_col].notna() & df[cfg.date_col].isin(missing)
                  & ~df[cfg.id_col].isin(args.uids)]
        best = have.groupby(cfg.id_col)[cfg.date_col].nunique().sort_values(ascending=False).head(6)
        if len(best):
            print("Stocks present on the most uncovered dates (add some to --uids; 1 API call each): "
                  + ", ".join(f"{uid} ({n})" for uid, n in best.items()))

    out = args.out or os.path.splitext(source)[0] + "_calib.csv"
    table = table.rename(columns={"date": cfg.date_col})
    table[cfg.date_col] = pd.to_datetime(table[cfg.date_col]).dt.strftime("%Y-%m-%d")
    table.to_csv(out, index=False, float_format="%.6g")
    print(f"\nWrote {out}")
    print("i.e. return % = (value - returns_zero[date]) / returns_per_pct[date]")
    if args.write:
        _write_config(args.config, {"returns_calibration_path": out},
                      remove=["returns_zero", "returns_per_pct"])
        print(f"Saved returns_calibration_path to {args.config}")


if __name__ == "__main__":
    main()
