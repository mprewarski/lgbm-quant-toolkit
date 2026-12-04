import json

import numpy as np
import pandas as pd
import pytest

from train_tool import metrics
from train_tool.config import load_config
from train_tool.folds import assign_rows, build_folds, holdout_months
from train_tool.trainer import rescore, run_training


def test_rolling_folds_match_p123_screen():
    # P123: 2005-01-01 to 2025-11-22, 16 training years, 20-week gap, 4 folds
    # -> holdout 13.5 months, results 2021-05-20 to 2025-11-22
    folds = build_folds("2005-01-01", "2025-11-22", "rolling", 4, 16.0, 20)
    assert len(folds) == 4
    assert round(holdout_months(folds), 1) == 13.5
    assert folds[0].train_start == pd.Timestamp("2005-01-01")
    assert abs((folds[0].holdout_start - pd.Timestamp("2021-05-20")).days) <= 1
    assert folds[-1].holdout_end == pd.Timestamp("2025-11-22")
    for prev, cur in zip(folds, folds[1:]):
        assert cur.holdout_start == prev.holdout_end  # back to back holdouts
        assert cur.train_start - prev.train_start == prev.holdout_end - prev.holdout_start  # rolling
    for f in folds:
        assert f.holdout_start - f.train_end == pd.Timedelta(weeks=20)


def test_expanding_folds_keep_start():
    folds = build_folds("2005-01-01", "2025-11-22", "expanding", 4, 16.0, 20)
    assert all(f.train_start == pd.Timestamp("2005-01-01") for f in folds)


def test_rows_never_in_train_and_holdout():
    dates = pd.Series(pd.date_range("2005-01-01", "2025-11-22", freq="W-SAT"))
    folds = build_folds("2005-01-01", "2025-11-22", "rolling", 4, 16.0, 20)
    for i, f in enumerate(folds):
        tr, ho = assign_rows(dates, f, i == len(folds) - 1)
        assert not (tr & ho).any()
        assert dates[tr].max() < dates[ho].min() - pd.Timedelta(weeks=19)


def test_quantiles_perfect_prediction():
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.date_range("2020-01-04", periods=20, freq="W-SAT"):
        y = rng.normal(size=100)
        rows.append(pd.DataFrame({"Date": d, "id": range(100), "target": y, "pred": y}))
    df = pd.concat(rows, ignore_index=True)
    res = metrics.evaluate(df, 10)
    assert res["spearman"] == pytest.approx(1.0)
    assert res["rmse"] == pytest.approx(0.0)
    assert res["tgt_high"] > res["tgt_low"]
    assert res["tgt_hl"] == pytest.approx(res["tgt_high"] - res["tgt_low"])
    assert list(res["target_buckets"].index) == list(range(1, 11))
    assert res["target_buckets"].is_monotonic_increasing
    assert "high_avg" not in res  # no return column -> no portfolio stats


def test_portfolio_stats_known_returns():
    # 2 stocks, 2 quantiles, 52 weekly dates: top stock always earns 1%, bottom 0%.
    dates = pd.date_range("2020-01-04", periods=52, freq="W-SAT")
    df = pd.concat([pd.DataFrame({"Date": d, "id": [1, 2], "target": [1.0, 0.0],
                                  "pred": [1.0, 0.0], "ret": [0.01, 0.0]}) for d in dates])
    res = metrics.evaluate(df, 2, slippage_pct=0.1)
    ppy = 365.25 / 7  # P123 annualizes weekly data with 52.18 periods
    assert res["high_avg"] == pytest.approx((1.01**ppy - 1) * 100)  # mean weekly, compounded
    assert res["high_cmp"] == pytest.approx((1.01**ppy - 1) * 100)
    assert res["low_avg"] == pytest.approx(0.0)
    assert res["hl_avg"] == pytest.approx((1.01**ppy - 1) * 100)
    assert res["high_turn"] == pytest.approx(0.0)  # same stock every week, no slippage


def test_portfolio_turnover_and_slippage():
    # The top stock alternates every week: 100% one-way turnover, 2 x 0.1% cost per week.
    dates = pd.date_range("2020-01-04", periods=53, freq="W-SAT")
    rows = []
    for i, d in enumerate(dates):
        top = 1 if i % 2 == 0 else 2
        rows.append(pd.DataFrame({"Date": d, "id": [1, 2], "target": 0.0,
                                  "pred": [1.0 if top == 1 else 0.0, 0.0 if top == 1 else 1.0],
                                  "ret": 0.0}))
    res = metrics.evaluate(pd.concat(rows), 2, slippage_pct=0.1)
    ppy = 365.25 / 7
    assert res["high_turn"] == pytest.approx(100 * ppy)
    mean = -0.002 * 52 / 53  # 2 x 0.1% every week except the first (initial purchase)
    assert res["high_avg"] == pytest.approx(((1 + mean) ** ppy - 1) * 100, rel=1e-6)


def test_annualize_matches_p123_portfolio_download():
    # Weekly High returns (in %) from a P123 Portfolio download: Compare All shows
    # Avg% = (1 + mean)^52.18 - 1 and SR = mean x 52.18 / (std x sqrt(52.18)).
    weekly = pd.Series([0.5, -0.2, 1.0, 0.3, -0.7, 0.9]) / 100
    ppy = 365.25 / 7
    avg, cmp_, sd, sr = metrics._annualize(weekly, ppy)
    assert avg == pytest.approx(((1 + weekly.mean()) ** ppy - 1) * 100)
    assert sd == pytest.approx(weekly.std() * ppy**0.5 * 100)
    assert sr == pytest.approx(weekly.mean() * ppy / (weekly.std() * ppy**0.5))


def test_calibrate_weekdays_handles_holidays():
    from train_tool.calibrate import fit
    days = pd.bdate_range("2022-08-01", "2022-10-31")
    days = days[days != pd.Timestamp("2022-09-05")]  # Labor Day
    rng = np.random.default_rng(3)
    prices = pd.DataFrame({"dt": days, "close": 100 * np.cumprod(1 + rng.normal(0, 0.01, len(days)))})
    sats = pd.date_range("2022-08-06", "2022-10-15", freq="W-SAT")
    idx = prices.set_index("dt")["close"]
    rows = []
    for d in sats:  # Future%Chg_D(5): close as of Monday -> close as of next Monday
        start = idx[idx.index <= d + pd.Timedelta(days=2)].iloc[-1]  # Labor Day -> Friday's close
        end = idx[idx.index <= d + pd.Timedelta(days=9)].iloc[-1]
        rows.append({"Date": d, "v": 0.5 + 0.07 * (end / start - 1) * 100})
    vals = pd.DataFrame(rows)
    zero, per_pct, r2, _ = fit(vals, prices, 5, "Date", "v", weekdays=True)
    assert zero == pytest.approx(0.5) and per_pct == pytest.approx(0.07) and r2 == pytest.approx(1.0)
    _, _, r2_bars, _ = fit(vals, prices, 5, "Date", "v", weekdays=False)
    assert r2_bars < r2  # 5 bars runs a day long in the Labor Day week


def test_end_to_end_and_rescore(tmp_path):
    rng = np.random.default_rng(1)
    dates = pd.date_range("2010-01-02", "2020-12-26", freq="W-SAT")
    parts = []
    for d in dates:
        x = rng.normal(size=(60, 3))
        parts.append(pd.DataFrame({
            "Date": d.strftime("%Y-%m-%d"), "P123 ID": range(60), "Ticker": "T",
            "a: \"odd\" name": x[:, 0], "b": x[:, 1], "c": x[:, 2],
            "TARGET": x[:, 0] * 0.5 + rng.normal(size=60),
        }))
    data = tmp_path / "data.csv"
    pd.concat(parts).to_csv(data, index=False)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({
        "_comment": "test",
        "data_path": str(data), "output_dir": str(tmp_path / "out"),
        "validation": {"method": "rolling", "folds": 2, "training_years": 6, "gap_weeks": 20},
        "runs": 2, "quantiles": 5, "n_jobs": 1,
        "models": [{"name": "m1", "params": {"n_estimators": 20, "num_leaves": 8,
                                              "subsample": 0.8, "subsample_freq": 1}}],
    }))
    cfg = load_config(str(cfg_path))
    run_training(cfg)
    runs = pd.read_csv(tmp_path / "out" / "runs.csv")
    assert len(runs) == 2 and (runs["spearman"] > 0.2).all() and (runs["tgt_hl"] > 0).all()
    assert (tmp_path / "out" / "summary.csv").exists()
    rescore(cfg, 10)
    q = pd.read_csv(tmp_path / "out" / "quantiles_10.csv")
    assert "q10" in q.columns and "mean" in q["run"].astype(str).tolist()
    # 2 runs -> the report has "mean" and "ensemble" views before the runs; no returns -> TARGET only
    page = (tmp_path / "out" / "report.html").read_text()
    payload = json.loads(page.split("const DATA = ", 1)[1].split(";\nconst META", 1)[0])
    assert [v["key"] for v in payload["models"][0]["views"]] == ["mean", "ensemble", "r1", "r2"]
    assert not payload["meta"]["has_returns"]


def _write_dataset(tmp_path, with_ret: bool):
    rng = np.random.default_rng(2)
    parts = []
    for d in pd.date_range("2010-01-02", "2020-12-26", freq="W-SAT"):
        x = rng.normal(size=(60, 2))
        ret = 0.01 * x[:, 0] + rng.normal(scale=0.02, size=60)
        part = pd.DataFrame({"Date": d.strftime("%Y-%m-%d"), "P123 ID": range(60), "Ticker": "T",
                             "a": x[:, 0], "b": x[:, 1], "TARGET": x[:, 0] + rng.normal(size=60)})
        if with_ret:
            part["Future%Chg(5)"] = 0.5 + 0.07 * ret * 100  # MinMax-style scaling
        parts.append(part)
    path = tmp_path / ("ret.csv" if with_ret else "data.csv")
    pd.concat(parts).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("separate_file", [False, True])
def test_returns_column_is_excluded_and_scored(tmp_path, separate_file):
    data = _write_dataset(tmp_path, with_ret=not separate_file)
    cfg = {"data_path": str(data), "output_dir": str(tmp_path / "out"),
           "returns_col": "Future%Chg(5)", "returns_zero": 0.5, "returns_per_pct": 0.07,
           "validation": {"folds": 2, "training_years": 6, "gap_weeks": 20},
           "runs": 1, "n_jobs": 1, "quantiles": 5,
           "models": [{"name": "m", "params": {"n_estimators": 20, "num_leaves": 8}}]}
    if separate_file:
        cfg["returns_path"] = str(_write_dataset(tmp_path, with_ret=True))
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    run_training(load_config(str(tmp_path / "cfg.json")))
    imp = pd.read_csv(tmp_path / "out" / "feature_importance.csv")
    assert set(imp["feature"]) == {"a", "b"}  # the return column never becomes a feature
    page = (tmp_path / "out" / "report.html").read_text()
    payload = json.loads(page.split("const DATA = ", 1)[1].split(";\nconst META", 1)[0])
    assert payload["meta"]["has_returns"] and payload["meta"]["quantiles"] == [10, 20, 50]
    q50 = payload["models"][0]["views"][0]["q"]["50"]
    assert len(q50["buckets"]["avg"]) == 50 and len(q50["weekly"]["high"]) == len(payload["models"][0]["dates"])
    runs = pd.read_csv(tmp_path / "out" / "runs.csv")
    assert runs.loc[0, "hl_avg"] > 0 and abs(runs.loc[0, "high_avg"]) < 500


def test_calibrate_reads_returns_path_and_flags_clipping(tmp_path, capsys):
    from train_tool import calibrate
    days = pd.bdate_range("2020-01-01", "2021-06-30")
    rng = np.random.default_rng(4)
    prices = pd.DataFrame({"dt": days, "close": 100 * np.cumprod(1 + rng.normal(0, 0.02, len(days)))})
    prices.to_csv(tmp_path / "calib_prices_7.csv", index=False)  # cached: no API call
    idx = prices.set_index("dt")["close"]
    rows = []
    for d in pd.date_range("2020-01-04", "2021-05-29", freq="W-SAT"):
        start = idx[idx.index <= d + pd.Timedelta(days=2)].iloc[-1]
        end = idx[idx.index <= d + pd.Timedelta(days=9)].iloc[-1]
        rows.append({"Date": d.strftime("%Y-%m-%d"), "P123 ID": 7, "Ticker": "X",
                     "Future%Chg_D(5)": round(0.5 + 0.07 * (end / start - 1) * 100, 4)})
    rets = pd.DataFrame(rows)
    (tmp_path / "data.csv").write_text("Date,P123 ID,Ticker,f,TARGET\n2020-01-04,7,X,0,0\n")
    cfg = {"data_path": str(tmp_path / "data.csv"), "output_dir": str(tmp_path / "out"),
           "returns_col": "Future%Chg_D(5)", "returns_path": str(tmp_path / "ret.csv"),
           "models": [{"name": "m", "params": {}}]}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))

    rets.to_csv(tmp_path / "ret.csv", index=False)
    calibrate.main(["--config", str(tmp_path / "cfg.json"), "--uids", "7"])
    out = capsys.readouterr().out
    assert "R2=1.00000" in out and "WARNING" not in out

    clipped = rets.assign(**{"Future%Chg_D(5)": rets["Future%Chg_D(5)"].clip(0.4, 0.6)})
    clipped.to_csv(tmp_path / "ret.csv", index=False)
    calibrate.main(["--config", str(tmp_path / "cfg.json"), "--uids", "7"])
    assert "clipped outliers" in capsys.readouterr().out


def test_clip_option_clips_features_and_target(tmp_path):
    from train_tool.trainer import load_dataset
    df = pd.DataFrame({"Date": ["2020-01-04"] * 4, "P123 ID": [1, 2, 3, 4], "Ticker": "T",
                       "a": [-9.0, -1.0, 1.0, 40.0], "TARGET": [69.0, 0.5, -0.5, -10.6]})
    df.to_csv(tmp_path / "d.csv", index=False)
    (tmp_path / "c.json").write_text(json.dumps({
        "data_path": str(tmp_path / "d.csv"), "output_dir": str(tmp_path / "o"),
        "preprocessing": {"clip": 2.5}, "models": [{"name": "m", "params": {}}]}))
    out, feats = load_dataset(load_config(str(tmp_path / "c.json")))
    assert feats == ["a"]
    assert out["a"].tolist() == [-2.5, -1.0, 1.0, 2.5]
    assert out["TARGET"].tolist() == [2.5, 0.5, -0.5, -2.5]


# --------------------------------------------------------------------------- ranking objectives
def test_rank_grades_equal_count_per_date():
    from train_tool.trainer import rank_grades
    dates = pd.Series(["d1"] * 10 + ["d2"] * 7)
    target = pd.Series(list(range(10)) + [5.0, -1.0, 3.0, 3.0, 9.0, 0.0, 2.0])
    g = rank_grades(target, dates, 5)
    assert g[:10].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]  # 10 stocks, 5 grades: 2 each
    d2 = g[10:]
    assert d2.min() == 0 and d2.max() == 4 and g.dtype == np.int32
    assert d2[1] == 0 and d2[4] == 4  # lowest / highest TARGET on that date
    assert d2[2] == d2[3]  # ties share a grade


def test_date_groups_are_contiguous_even_if_rows_are_not_sorted():
    from train_tool.trainer import _date_groups
    dates = pd.Series(pd.to_datetime(["2020-01-11", "2020-01-04", "2020-01-11", "2020-01-04", "2020-01-18"]))
    mask = pd.Series([True, True, True, True, False])
    pos, counts = _date_groups(dates, mask)
    assert counts.tolist() == [2, 2] and pos.tolist() == [1, 3, 0, 2]


def _ranking_cfg(tmp_path, extra_model=None, **top):
    rng = np.random.default_rng(5)
    parts = []
    for d in pd.date_range("2010-01-02", "2020-12-26", freq="W-SAT"):
        x = rng.normal(size=(60, 3))
        parts.append(pd.DataFrame({"Date": d.strftime("%Y-%m-%d"), "P123 ID": range(60), "Ticker": "T",
                                   "a": x[:, 0], "b": x[:, 1], "c": x[:, 2],
                                   "TARGET": x[:, 0] * 0.5 + rng.normal(size=60)}))
    df = pd.concat(parts).sample(frac=1.0, random_state=0)  # rows not in date order
    data = tmp_path / "data.csv"
    df.to_csv(data, index=False)
    common = {"n_estimators": 20, "num_leaves": 8, "subsample": 0.8, "subsample_freq": 1}
    models = [{"name": "reg", "params": common},
              {"name": "xendcg", "params": {**common, "objective": "rank_xendcg"}}]
    if extra_model:
        models.append(extra_model)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({
        "data_path": str(data), "output_dir": str(tmp_path / "out"),
        "validation": {"method": "rolling", "folds": 2, "training_years": 6, "gap_weeks": 20},
        "runs": 2, "quantiles": 5, "n_jobs": 1, "models": models, **top}))
    return str(cfg_path)


def test_rank_xendcg_end_to_end(tmp_path):
    cfg = load_config(_ranking_cfg(tmp_path, {"name": "lambdarank", "rank_grades": 10,
                                              "params": {"n_estimators": 20, "objective": "lambdarank"}}))
    assert [m.is_ranking for m in cfg.models] == [False, True, True]
    assert [cfg.grades_for(m) for m in cfg.models[1:]] == [5, 10]
    text = run_training(cfg)
    runs = pd.read_csv(tmp_path / "out" / "runs.csv")
    rank = runs[runs["model"] != "reg"]
    assert rank["rmse"].isna().all() and rank["r2"].isna().all()  # scores, not TARGET values
    assert runs.loc[runs["model"] == "reg", "rmse"].notna().all()
    assert (runs["spearman"] > 0.2).all() and (runs["ic_mean"] > 0.2).all() and (runs["tgt_hl"] > 0).all()
    assert "n/a" in text
    ens = pd.read_csv(tmp_path / "out" / "ensemble.csv")
    assert ens.loc[ens["model"] == "xendcg", "rmse"].isna().all()
    rescore(cfg, 10)  # rescoring keeps RMSE blank for ranking models
    runs = pd.read_csv(tmp_path / "out" / "runs.csv")
    assert runs.loc[runs["model"] == "xendcg", "rmse"].isna().all()
    page = (tmp_path / "out" / "report.html").read_text()
    payload = json.loads(page.split("const DATA = ", 1)[1].split(";\nconst META", 1)[0])
    assert [m["ranking"] for m in payload["models"]] == [False, True, True]
    assert payload["models"][1]["params"]["rank_grades"] == 5


def test_rank_xendcg_runs_differ_by_seed(tmp_path):
    cfg = load_config(_ranking_cfg(tmp_path))
    run_training(cfg)
    preds = sorted((tmp_path / "out" / "predictions").glob("xendcg__run*"))
    a, b = (pd.read_csv(p)["pred"].to_numpy() for p in preds)
    assert not np.allclose(a, b)


def test_rank_config_validation(tmp_path):
    with pytest.raises(ValueError, match="rank_grades must be"):
        load_config(_ranking_cfg(tmp_path, rank_grades=40))
    with pytest.raises(ValueError, match="only applies to ranking"):
        load_config(_ranking_cfg(tmp_path, {"name": "bad", "rank_grades": 5, "params": {}}))
    # a longer label_gain allows more grades (lambdarank)
    cfg = load_config(_ranking_cfg(tmp_path, {"name": "lr", "rank_grades": 40,
                                              "params": {"objective": "lambdarank", "label_gain": list(range(40))}}))
    assert cfg.grades_for(cfg.models[-1]) == 40


def test_warns_when_lightgbm_stops_early(tmp_path, caplog):
    import logging
    cfg = load_config(_ranking_cfg(tmp_path))
    cfg.models = [m for m in cfg.models if m.name == "xendcg"]
    cfg.models[0].params["min_split_gain"] = 1e6
    cfg.runs, cfg.html_report = 1, False
    with caplog.at_level(logging.WARNING, logger="train_tool"):
        run_training(cfg)
    assert "stopped after" in caplog.text


def test_calibrate_date_scope_fits_each_date(tmp_path, capsys):
    """Date-scope MinMax: every week has its own zero / scale; one line can't fit, per-date fits can."""
    from train_tool import calibrate
    days = pd.bdate_range("2020-01-01", "2021-06-30")
    rng = np.random.default_rng(5)
    sats = pd.date_range("2020-01-04", "2021-05-29", freq="W-SAT")
    low = rng.normal(-6, 2, len(sats))  # that week's trimmed min return, %
    width = rng.uniform(8, 16, len(sats))  # trimmed max - min, %
    rows = []
    for uid in range(1, 7):
        prices = pd.DataFrame({"dt": days, "close": 100 * np.cumprod(1 + rng.normal(0, 0.03, len(days)))})
        prices.to_csv(tmp_path / f"calib_prices_{uid}.csv", index=False)
        idx = prices.set_index("dt")["close"]
        for i, d in enumerate(sats):
            if uid == 6 and i % 3:  # a short-lived stock: on a third of the dates only
                continue
            start = idx[idx.index <= d + pd.Timedelta(days=2)].iloc[-1]
            end = idx[idx.index <= d + pd.Timedelta(days=9)].iloc[-1]
            ret = (end / start - 1) * 100
            rows.append({"Date": d.strftime("%Y-%m-%d"), "P123 ID": uid, "Ticker": "X",
                         "Future%Chg_D(5)": round((ret - low[i]) / width[i], 2)})
    pd.DataFrame(rows).to_csv(tmp_path / "ret.csv", index=False)
    (tmp_path / "data.csv").write_text("Date,P123 ID,Ticker,f,TARGET\n2020-01-04,1,X,0,0\n")
    cfg = {"data_path": str(tmp_path / "data.csv"), "output_dir": str(tmp_path / "out"),
           "returns_col": "Future%Chg_D(5)", "returns_path": str(tmp_path / "ret.csv"),
           "returns_zero": 0.5, "returns_per_pct": 0.05, "models": [{"name": "m", "params": {}}]}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))

    calibrate.main(["--config", str(tmp_path / "cfg.json"), "--uids", "1", "2", "3", "4", "5", "--write"])
    out = capsys.readouterr().out
    assert "Date scope" in out and "WARNING" not in out
    table = pd.read_csv(tmp_path / "ret_calib.csv")
    assert table["returns_per_pct"].notna().all() and (table["refs"] == 5).all()
    assert np.allclose(table["returns_per_pct"], 1 / width, rtol=0.03)
    assert np.allclose(-table["returns_zero"] / table["returns_per_pct"], low, atol=0.15)
    saved = json.loads((tmp_path / "cfg.json").read_text())
    assert saved["returns_calibration_path"] == str(tmp_path / "ret_calib.csv")
    assert "returns_zero" not in saved and "returns_per_pct" not in saved
    assert list(saved).index("returns_calibration_path") == list(saved).index("returns_path") + 1

    # two stocks on every date, a third on a third of them: still calibrated, but only those
    # dates can be checked; forcing Dataset scope warns
    calibrate.main(["--config", str(tmp_path / "cfg.json"), "--uids", "1", "6", "--scope", "dataset"])
    assert "may not be Dataset-scope" in capsys.readouterr().out


def test_calibrate_reports_uncovered_dates(tmp_path):
    from train_tool.calibrate import fit_per_date
    pts = pd.DataFrame({"date": pd.to_datetime(["2020-01-04"] * 3 + ["2020-01-11"]),
                        "value": [0.1, 0.5, 0.9, 0.4], "ret": [-4.0, 0.0, 4.0, 1.0]})
    table = fit_per_date(pts, step=0.01)
    assert table.loc[0, "returns_per_pct"] == pytest.approx(0.1)
    assert table.loc[0, "returns_zero"] == pytest.approx(0.5)
    assert np.isnan(table.loc[1, "returns_per_pct"])  # one stock can't fix two unknowns


def test_returns_calibration_path_maps_each_date(tmp_path):
    from train_tool.trainer import RET_COL, load_dataset
    df = pd.DataFrame({"Date": ["2020-01-04", "2020-01-04", "2020-01-11", "2020-01-18"],
                       "P123 ID": [1, 2, 1, 1], "Ticker": "T", "a": [0.0, 1.0, 2.0, 3.0],
                       "TARGET": 0.0, "Future%Chg_D(5)": [0.6, 0.4, 0.6, 0.6]})
    df.to_csv(tmp_path / "d.csv", index=False)
    pd.DataFrame({"Date": ["2020-01-04", "2020-01-11"], "returns_zero": [0.5, 0.4],
                  "returns_per_pct": [0.1, 0.05]}).to_csv(tmp_path / "cal.csv", index=False)
    (tmp_path / "c.json").write_text(json.dumps({
        "data_path": str(tmp_path / "d.csv"), "output_dir": str(tmp_path / "o"),
        "returns_col": "Future%Chg_D(5)", "returns_calibration_path": str(tmp_path / "cal.csv"),
        "models": [{"name": "m", "params": {}}]}))
    out, feats = load_dataset(load_config(str(tmp_path / "c.json")))
    assert feats == ["a"]
    ret = out[RET_COL].tolist()
    assert ret[:3] == pytest.approx([0.01, -0.01, 0.04]) and np.isnan(ret[3])


def test_compare_p123_matches_its_own_download(tmp_path, capsys):
    """A P123-format download built from the local buckets must compare equal to them."""
    from train_tool import compare_p123
    rng = np.random.default_rng(6)
    dates = pd.date_range("2021-01-02", periods=60, freq="W-SAT")
    pred = pd.concat([pd.DataFrame({"Date": d, "id": np.arange(40), "fold": 1, "target": 0.0,
                                    "pred": rng.normal(size=40), "ret": rng.normal(0.002, 0.03, 40)})
                      for d in dates])
    (tmp_path / "out" / "predictions").mkdir(parents=True)
    pred.to_csv(tmp_path / "out" / "predictions" / "m__run1__seed1.csv.gz", index=False)
    net, turn, cnt, univ = compare_p123.local_buckets(pred.assign(Date=pd.to_datetime(pred["Date"])), 10, 0.1)
    perf = {"Period": dates.strftime("%Y-%m-%d"), "Universe Ret": univ.values * 100, "Benchmark Ret": 0.0}
    for b in range(1, 11):
        perf[f"Ret{b}"], perf[f"Cnt{b}"] = net[b].values * 100, cnt[b].values.astype(int)
        perf[f"Turn{b}"] = turn[b].fillna(0).values * 100
    pd.DataFrame(perf).to_csv(tmp_path / "perf.csv", index=False)
    (tmp_path / "cfg.json").write_text(json.dumps({
        "data_path": "x.csv", "output_dir": str(tmp_path / "out"), "models": [{"name": "m", "params": {}}]}))

    compare_p123.main(["--config", str(tmp_path / "cfg.json"), "--perf", str(tmp_path / "perf.csv")])
    out = capsys.readouterr().out
    rows = [l for l in out.splitlines() if l.startswith(("Stocks/week", "Universe", "High Avg", "H-L", "Top tenth Avg"))]
    assert len(rows) == 5
    for line in rows:
        p123, local = line.split()[-2:]
        assert p123 == local, line
    assert "WARNING" not in out and "correlation with P123 1.0000" in out
