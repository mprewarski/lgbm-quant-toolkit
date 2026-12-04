# LightGBM Quant Toolkit — project notes for Claude

## What this project is
Tools for building LightGBM stock-return models on **Portfolio123 (P123)**. Datasets are
built and downloaded from P123's AI Factor, analyzed and tuned locally with these tools,
and the findings go back into P123 (feature set changes, hyperparameters). Use the
`portfolio123` skill for anything about P123 formulas, factors, ranking systems, AI Factor
or the API.

I would like to add capability to mimic the Portfolio123 model training, except greatly improve it
Portfolio123


`README.md` is the user manual for the tools. Keep it in sync when tool behavior or
config options change.

## Layout
```
feature_analysis_tool/  importance, stability (PSI), correlation/VIF, leakage flags, SHAP
optuna_tool/            LightGBM hyperparameter search with Optuna
shap_tool/              SHAP values, dependence/interaction plots, low-importance features
feature_stats_tool/     per-feature distribution stats, histograms, stats over time, data-quality flags
train_tool/             P123 AI Factor-style training: rolling CV folds, multi-seed runs, RMSE/Spearman/quantile stats;
                        train_tool.feature_test: remove/add features one at a time, paired-by-seed comparison
                        train_tool.compare_p123: side by side with a P123 Portfolio download
p123_client.py          shared P123 API client (credentials from .env)
data_io.py              read_table(): every tool loads datasets through it, CSV or Parquet by extension
data/                   P123 datasets, CSV or Parquet (gitignored, 20-250 MB each)
models/<model>/         one folder per model: *_config.json, train prompt XML, outputs/
docs/                   tool design specs (docs/design/), notes
scripts/                one-off helpers
tests/                  pytest tests
```
Run tools from the repo root, pointing at a model's config:
`python -m optuna_tool --config models/sp500/optuna_config.json`.
All paths in configs are relative to the repo root.

## Models
| Folder | Universe | Target | Dataset(s) |
|---|---|---|---|
| `models/sp500` (main model) | S&P 500 (IVV), benchmark SPY | 9MRel = `FutureRel%Chg_D(190, #Bench)`, weekly, 2005–2025 | `data/SP500-9MRel-ZsDs-Y-19-64-B.csv` (Optuna, SHAP); `data/sp500-y-31-62.csv` (feature analysis); `data/sp500_Y-34-61.csv` (feature stats, newest) |
| `models/us_smcap_3mtot` | US Small Cap | 3MTot = `Future%Chg_D(65)`, weekly | `data/US_SmCap_3MTot_RankData_S-56-70.csv` |
| `models/canada` | Canadian small caps | ~6-month return (TARGET missing for the last 26 weeks), weekly, 2005-2026, normalized by date | `data/can_smcap_30.csv` (30 features, features and TARGET clipped at +-3.5); returns `data/can_smcap_fut_5.csv`. `data/can_smcap_33_2w.parquet`: every 2 weeks, 33 features (see below) |

Each model's `train_prompt.xml` / `model_prompt.xml` has the full P123 AI Factor setup
(normalization, validation, feature formulas). To add a model: create
`models/<name>/`, copy configs from an existing model, change `data_path`, `output_dir`,
`log_path`, `storage_path`, `study_name` and `gap_days`.

Dataset CSV columns: `Date`, `P123 ID`, `Ticker`, features..., `Sub-Sector Code`
(categorical), `TARGET`. Always exclude `P123 ID` and `Ticker` from features.

## Rules that matter
- **No random splits on this data.** Rows are stock × week, and targets look months ahead,
  so a shuffled split leaks future returns into training. Split by date with a gap at least
  as long as the target horizon (`gap_days`: ~280 for 9-month targets, ~100 for 3-month).
  The Optuna tool's `split_method` defaults to `"time"`; `"random"` is only for
  non-time-series data.
- Use a new Optuna `study_name` whenever the split, data or target changes. Studies with
  `load_if_exists` otherwise mix old and new trials. (The old `lgbm_optuna` study in
  `models/sp500/outputs/optuna/study.db` was scored on a random split — don't reuse it.)
- Features in P123 datasets are already normalized (Z-score or rank by date). Without a
  P123 data license, downloads fail for features whose step 1 and step 2 normalization
  are both Skip (see `docs/p123_dataset_download_note.txt`).
- Never print, log or commit the API key. Credentials live in `.env` (gitignored);
  `.env.example` is the template.
- P123 API calls use the account's API credits; avoid unnecessary or repeated calls.
- `Sub-Sector Code` arrives Z-score normalized in the SP500 datasets (values like -0.74, 3.0), not as raw codes,
  because Skip/Skip features can't be downloaded without a data license. Treat it as categorical anyway.
- `train_tool` mimics P123 validation (folds, NAs to the middle, rows >30% NA dropped). Portfolio
  stats (Avg%, SR, Turn%) need weekly returns: `data/sp500_Y-34-61_fut5.csv` holds P123's
  `Future%Chg(5)` (MinMax, Dataset scope, unclipped) and is joined via `returns_path`; map it back to
  percent with `python -m train_tool.calibrate`. Download returns separately from training data,
  with outlier clipping OFF: clipping (Z-score or MinMax) cuts big weekly moves; MinMax + clip pins
  ~7.5% of values at exactly 0 and 1 (`calibrate` warns). `data/sp500_fut_5.csv` (Future%Chg_D(5), MinMax,
  unclipped; zero 0.48568, per_pct 0.088849) is the current returns file.
- Returns normalized by date need one mapping per date: `calibrate` detects R2 < 0.99 and fits each
  date from 5-8 reference stocks (`returns_calibration_path`). Prefer Dataset scope for the returns
  file even when the training data is by date. Canada's `data/can_smcap_fut_5.csv` is now Dataset scope
  (MinMax, unclipped; zero 0.48065, per_pct 0.055446 from 47873 + 47537, R2 0.9999).
- P123's Universe Ret (and so the train tool's universe stat) is the stock-weighted average of the
  buckets' NET returns, i.e. after slippage. Compare with `python -m train_tool.compare_p123 --config ...
  --perf <P123 Portfolio download>`.
- Canada vs P123 (Nov 25; `data/can_smcap_perf.csv` 50 buckets, `can_smcap_perf20.csv` 20 buckets,
  `can_smcap_lift.csv`): returns and TARGET match (holdout TARGET std 1.442 P123 vs 1.435 local). P123 holds
  ~232 stocks/week (lift: 61,868 holdout rows) vs local 254: the AI Factor has Additional Universe Rules
  (min liquidity 10000 USD, min price 0.5 USD, min 260 price bars) that the dataset download does not apply.
  The rows P123 drops have ABOVE-average TARGET (~0.14). A proxy (drop stocks < 52 weeks in the CSV) matched
  the count but dropped the wrong rows (TARGET -0.40) and did not close the gap: removed. P123's top tenth
  beats local by ~0.25-0.3%/week (t 2.4-3.2); top 1% actual TARGET 0.57 vs local 0.01-0.44. Next step: a
  dataset that carries the rules (re-download with them applied, or a pass/fail formula column).
  Also: gap_weeks 20 < the 26-week target.
- Nov 26: `data/can_smcap_30.csv` re-downloaded with price > 0.5 applied: 235.7 stocks/week vs P123 231.7,
  universe corr 0.9996, holdout TARGET 0.059 / 1.441 vs P123 lift 0.054 / 1.442 (target normalization by
  date is the same on both sides). Local prediction percentiles match P123's lift within ~0.02-0.09 and
  actual TARGET matches at every percentile EXCEPT the top 1% (P123 0.57, local 0.01-0.13). High (20 buckets)
  49.7 vs local 18-33; top tenth gap ~+10 pts/yr, t ~2. P123 leads in only 54% of weeks; 10 weeks carry
  54 of the 85 points of gap. Local top 1% = ~85 stocks, a few repeated (MRE, ACQ, DII.B, SOL). SOL:CAN is
  only 49 weeks old in the data (P123's 260-bar rule would drop it); removing it adds 1.3-2.3 to High.
  Still missing: liquidity >= 10000 USD and 260-bar rules (~4 stocks/week).
- To compare with P123, the training dataset must use the same normalization settings as the P123
  run (Z-score, trim 7.5%, outlier clip, limit 2.5 for the SP500 Y-34-61 runs). Check: the holdout
  TARGET should have P123's mean/std from its Lift download (`data/lift-data.csv`: -0.190 / 1.392).
  `data/sp500_Y-34-61_zscore.csv` (trim 7.5%, downloaded unclipped) + `"clip": 2.5` in
  `train_config_zscore.json` gives holdout -0.188 / 1.390: matches. (`data/sp500_Y-34-61.csv` is capped at +-3.)
- Status of the P123 comparison (lvs=20, 3 runs each, Nov 20): RMSE, High/Low Avg%, SR, SD and turnover
  are close; Spearman is not (local ~0.00 vs P123 0.036-0.053). Not the cause: return calibration,
  trim/clip, per-fold target normalization (tested). Local predictions sit ~0.08 below P123's at every
  percentile of the lift chart. Results: `models/sp500/outputs/train_zscore_p123check/`.
- P123 Z-score = (x - mean) / std with mean/std from the data after trimming 7.5% from EACH tail,
  then clipped at the outlier limit. Rebuilding the TARGET this way from the MinMax file
  (`sp500_Y-34-61_fut5.csv`, linear in the raw return) gives holdout -0.184 / 1.388 vs P123 -0.190 / 1.392.
- P123's `_D` functions count weekdays (holidays included): `FutureRel%Chg_D(190)` leaves exactly
  38 weeks without a target.
- P123 portfolio conventions (verified exactly against its Portfolio download `data/perf.csv`):
  price returns (no dividends) over a calendar week, first trading day after Saturday to the first
  after the next Saturday. `Future%Chg_D(5)` = close as of Monday to close as of next Monday (holiday ->
  previous close); `Future%Chg(5)` = next trading day + 5 bars. Each is a day off in ~20% of weeks;
  slippage 0.1% per buy and sell; Avg% = (1 + mean weekly)^52.18 - 1; SR = mean x 52.18 / SD.
- Feature tests (`python -m train_tool.feature_test --config models/sp500/feature_test_remove.json`):
  every feature set uses the same seeds; judge a feature by its paired difference vs baseline and its t
  (shown from 3 runs). Seed noise is large (P123 H-L varies ~4 points between identical runs), so don't
  act on a single 2-3 run result. Finished runs are cached by a fingerprint and reused.
- `train_tool` ranking mode: `"objective": "rank_xendcg"` (or `lambdarank`) in a model's params trains an
  LGBMRanker, one query group per date, labels = per-date TARGET grades (`rank_grades`, default 5; xendcg
  weights 2^grade, so more grades = more top-heavy). Predictions are scores: RMSE/R2 n/a. Regression
  hyperparameters don't transfer: `min_split_gain` 0.4 stops xendcg trees at ~3 leaves. Example:
  `models/sp500/train_config_xendcg.json`. P123 has no ranking objective.
- Tune ranking models with the Optuna fold-based mode (config with `train_config`, e.g.
  `models/sp500/optuna_xendcg.json`): trials run the train tool's folds, scored on IC/date or H-L.
  Tune on data ending >= target horizon before the train tool's holdouts (`train_overrides`), then check
  `best_train_config.json` with the train tool on the untouched holdouts.
  `models/sp500/optuna_xendcg_trainfolds.json` tunes on the train tool's own folds instead (no untouched
  check; the tool flags the overlap). Nov 24: tuning to 2020-08 gave IC 0.11 but -0.03 on 2021-25; regression A
  showed the same drop (0.10 -> -0.01): regime change, not a bug (2019-20 fold dominated; Beta5Y IC flips sign).
- Nov 24: xendcg trainfolds study picked min_split_gain ~0.49 -> LightGBM stopped after ~58 trees, 4-7 features
  (IC -0.016); same params with min_split_gain 0 use all 63 features but IC -0.056 on 2021-25. Ranking split
  gains ~0.03: min_split_gain is no longer searched for rankers (fixed 0). eval_at has no effect on training.
- A new dataset: run `feature_stats_tool` on it first to check ranges, missing values and clipping.
- Parquet downloads (`data/can_smcap_33_2w.parquet`, Dec 4): columns `StockID` (not `P123 ID`), `Target` (not
  `TARGET`), feature names carry the normalization (`X (Skip + Date)`), and `Future Perf` = raw forward return in %
  over the 2-week period (capped at 100; matches compounded weekly returns from can_smcap_fut_5, r 0.999). Never a
  feature. For the train tool: `id_col` StockID, `returns_col` "Future Perf", `returns_zero` 0, `returns_per_pct` 1.
  NAs arrive as 0 (no NaN; e.g. P/E to Revenue Growth 53% zeros), so `max_na_pct` drops nothing. Rows without a
  target are already removed (ends 2026-05-23). Target = old can_smcap_30 TARGET (r 0.9999 on 146k matched rows,
  full precision vs 2 decimals). 262 stocks/date vs 278 in can_smcap_30 on the same dates; 57% of the missing rows
  had no TARGET. Config: `models/canada/feature_stats_config_2w.json`. Periods per year come from the date spacing (26.09).

## Environment
- Python 3.14 venv in `venv/` (macOS). `pip install -r requirements.txt`.
- Check API credentials: `python -m p123_client`.
- Tests: `python -m pytest tests`.
