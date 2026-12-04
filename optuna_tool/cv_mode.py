"""Optuna on the train tool's rolling folds, for ranking (rank_xendcg, lambdarank) or
regression objectives, scored on what the train tool reports (IC/date, H-L, ...).

    python -m optuna_tool --config models/sp500/optuna_xendcg.json

A config with a "train_config" key runs this mode. Each trial trains one model per fold
exactly like `python -m train_tool` (same data loading, NA handling, clipping, folds,
returns and ranking labels) and is scored on the pooled holdout predictions of all folds.
No early stopping, like P123.

Tune on a period that ends before the train tool's holdouts (`train_overrides`, e.g. an
earlier `dataset_end`), then check the best model on those untouched holdouts with the
`best_train_config.json` this writes. Tuning on the same holdouts you judge the model on
picks hyperparameters that fit that period's noise.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd

from data_io import read_table

from train_tool import metrics
from train_tool.config import RANK_OBJECTIVES, ModelSpec, load_config
from train_tool.folds import build_folds
from train_tool.trainer import load_dataset, train_run

from .utils import dump_json, ensure_dir, setup_logger

# Objective metrics: all higher-is-better. Portfolio ones need returns_col in the train config.
METRICS = {
    "ic_mean": "mean per-date Spearman (IC/date)",
    "spearman": "Spearman, all holdout rows pooled",
    "tgt_hl": "mean TARGET of the High minus the Low quantile",
    "hl_avg": "High minus Low Avg% (annualized, after slippage)",
    "hl_sr": "High minus Low Sharpe ratio",
    "high_avg": "High quantile Avg% (annualized, after slippage)",
    "high_sr": "High quantile Sharpe ratio",
}
PORTFOLIO_METRICS = {"hl_avg", "hl_sr", "high_avg", "high_sr"}
# Also stored per trial, for the report and results.json
EXTRA_METRICS = ["ic_mean", "spearman", "tgt_hl", "hl_avg", "high_avg", "low_avg", "high_turn"]

# name: (min, max, type, log). "rank_grades" only applies to ranking objectives.
DEFAULT_RANGES: Dict[str, Tuple[float, float, str, bool]] = {
    "learning_rate": (0.005, 0.1, "float", True),
    "n_estimators": (100, 1200, "int", False),
    "num_leaves": (8, 64, "int", False),
    "max_depth": (3, 12, "int", False),
    "min_child_samples": (20, 2000, "int", True),
    "subsample": (0.5, 1.0, "float", False),
    "colsample_bytree": (0.3, 1.0, "float", False),
    "reg_alpha": (1e-3, 10.0, "float", True),
    "reg_lambda": (1e-3, 30.0, "float", True),
    "min_split_gain": (0.0, 0.5, "float", False),
    "rank_grades": (3, 10, "int", False),
}


@dataclass
class CVTuneConfig:
    train_config: str
    output_dir: str
    study_name: str
    objective: str = "rank_xendcg"  # any LightGBM objective; ranking ones get per-date groups
    metric: str = "ic_mean"
    quantiles: int = 10
    # TrainConfig fields to change for tuning, e.g. {"dataset_end": "2020-08-29", "training_years": 10}
    train_overrides: Dict[str, Any] = field(default_factory=dict)
    runs_per_trial: int = 1  # seeds per trial; the metric is averaged over them
    base_seed: int = 1
    n_trials: int = 50
    timeout: Optional[int] = None
    sampler_seed: int = 42
    enable_pruning: bool = True
    prune_startup_trials: int = 10  # trials that are never pruned (the pruner's reference)
    prune_warmup_folds: int = 2  # folds a trial always finishes before it can be pruned
    n_jobs: Optional[int] = None  # None = the train config's
    fixed_params: Dict[str, Any] = field(default_factory=dict)  # LightGBM params not searched
    # {"name": {"min": .., "max": .., "log": bool, "type": "int"|"float"}}; names not in
    # DEFAULT_RANGES are searched too; a name in fixed_params is not searched.
    param_ranges: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    storage_path: Optional[str] = None  # default <output_dir>/study.db
    log_level: str = "INFO"
    log_path: Optional[str] = None

    @property
    def ranking(self) -> bool:
        return self.objective.lower() in RANK_OBJECTIVES


def is_cv_config(raw: Dict[str, Any]) -> bool:
    return "train_config" in raw


def load_cv_config(raw: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> CVTuneConfig:
    raw = {k: v for k, v in raw.items() if not k.startswith("_")}
    raw.update({k: v for k, v in (overrides or {}).items() if v is not None})
    unknown = sorted(set(raw) - set(CVTuneConfig.__dataclass_fields__))
    if unknown:
        raise ValueError(f"Unknown keys for the fold-based (train_config) Optuna mode: {unknown}")
    cfg = CVTuneConfig(**raw)
    if cfg.metric not in METRICS:
        raise ValueError(f"metric must be one of {sorted(METRICS)}")
    if "objective" in cfg.fixed_params or "objective" in cfg.param_ranges:
        raise ValueError("Set the objective with the top-level 'objective' key")
    return cfg


def search_space(cfg: CVTuneConfig) -> Dict[str, Tuple[float, float, str, bool]]:
    space = dict(DEFAULT_RANGES)
    if not cfg.ranking:
        space.pop("rank_grades")
    else:
        # Ranking split gains are tiny once the model has fit for a while (median ~0.03 on the SP500
        # data), so any min_split_gain worth searching on the regression scale stops training after a
        # few trees: Optuna can then "turn the model off". Not searched unless param_ranges asks.
        space.pop("min_split_gain")
    for name, entry in cfg.param_ranges.items():
        if name == "rank_grades" and not cfg.ranking:
            raise ValueError("rank_grades only applies to ranking objectives")
        lo, hi, kind, log = space.get(name, (None, None, None, False))
        lo, hi = entry.get("min", lo), entry.get("max", hi)
        if lo is None or hi is None:
            raise ValueError(f"param_ranges[{name!r}] needs min and max")
        kind = entry.get("type", kind or ("int" if isinstance(lo, int) and isinstance(hi, int) else "float"))
        log = bool(entry.get("log", log))
        if lo > hi or (log and lo <= 0):
            raise ValueError(f"Invalid range for {name!r}: {entry}")
        space[name] = (lo, hi, kind, log)
    for name in cfg.fixed_params:
        space.pop(name, None)
    if cfg.ranking and "rank_grades" in space:
        lo, hi = space["rank_grades"][:2]
        if lo < 2 or hi > 31:  # 0 or 1 grade = every stock gets the same label: nothing to learn
            raise ValueError(f"rank_grades range must be within 2..31, got {lo}..{hi}")
    return space


def suggest(trial: optuna.Trial, space) -> Tuple[Dict[str, Any], Optional[int]]:
    params: Dict[str, Any] = {}
    for name, (lo, hi, kind, log) in space.items():
        if lo == hi:
            params[name] = lo
        elif kind == "int":
            params[name] = trial.suggest_int(name, int(lo), int(hi), log=log)
        else:
            params[name] = trial.suggest_float(name, float(lo), float(hi), log=log)
    grades = params.pop("rank_grades", None)
    return params, grades


def _fingerprint(cfg: CVTuneConfig, train_cfg, n_features: int) -> str:
    """Everything that changes what a trial's score means. A resumed study must match."""
    blob = {
        "data": train_cfg.data_path, "returns": [train_cfg.returns_path, train_cfg.returns_col],
        "target": train_cfg.target_col, "n_features": n_features,
        "features": [train_cfg.features, train_cfg.drop_features, train_cfg.exclude_columns],
        "validation": [train_cfg.validation_method, train_cfg.folds, train_cfg.training_years, train_cfg.gap_weeks],
        "period": [train_cfg.dataset_start, train_cfg.dataset_end],
        "prep": [train_cfg.na_fill, train_cfg.max_na_pct, train_cfg.clip, train_cfg.categorical_columns],
        "objective": cfg.objective, "metric": cfg.metric, "quantiles": cfg.quantiles,
        "seeds": [cfg.runs_per_trial, cfg.base_seed], "fixed": cfg.fixed_params,
        "rank_grades": None if cfg.ranking and "rank_grades" in search_space(cfg) else train_cfg.rank_grades,
    }
    return hashlib.sha1(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _score(pred: pd.DataFrame, cfg: CVTuneConfig, slippage: float) -> Dict[str, float]:
    res = metrics.evaluate(pred, cfg.quantiles, slippage, scores_only=cfg.ranking)
    return {k: float(res[k]) for k in set(EXTRA_METRICS) | {cfg.metric} if k in res}


class CVTuner:
    def __init__(self, cfg: CVTuneConfig) -> None:
        self.cfg = cfg
        ensure_dir(cfg.output_dir)
        self.log = setup_logger("optuna_tool", cfg.log_level, cfg.log_path or os.path.join(cfg.output_dir, "run.log"))
        overrides = dict(cfg.train_overrides)
        overrides["output_dir"] = cfg.output_dir
        self.train_cfg = load_config(cfg.train_config, overrides)
        if cfg.n_jobs is not None:
            self.train_cfg.n_jobs = cfg.n_jobs
        if cfg.metric in PORTFOLIO_METRICS and not self.train_cfg.returns_col:
            raise ValueError(f"metric {cfg.metric!r} needs returns_col in the train config")
        self.space = search_space(cfg)

    def _storage(self) -> str:
        path = self.cfg.storage_path or os.path.join(self.cfg.output_dir, "study.db")
        ensure_dir(os.path.dirname(path) or ".")
        return f"sqlite:///{path}"

    def _objective(self, trial: optuna.Trial, df, features, folds) -> float:
        cfg, tcfg = self.cfg, self.train_cfg
        params, grades = suggest(trial, self.space)
        params = {**params, **cfg.fixed_params, "objective": cfg.objective}
        if params.get("subsample", 1.0) < 1.0:
            params.setdefault("subsample_freq", 1)
        spec = ModelSpec(name=f"trial {trial.number}", params=params,
                         rank_grades=grades if cfg.ranking else None)
        seeds = [cfg.base_seed + i for i in range(cfg.runs_per_trial)]
        scores, fold_scores = [], []
        for k, seed in enumerate(seeds):
            parts: List[pd.DataFrame] = []

            def on_fold(i: int, part: pd.DataFrame) -> None:
                parts.append(part)
                if k == 0:
                    so_far = _score(pd.concat(parts, ignore_index=True), cfg, tcfg.slippage_pct)
                    fold_scores.append(_score(part, cfg, tcfg.slippage_pct)[cfg.metric])
                    value = so_far[cfg.metric]
                    if cfg.enable_pruning and not math.isnan(value):
                        trial.report(value, step=i)
                        if trial.should_prune():
                            raise optuna.TrialPruned(f"pruned after fold {i + 1}: {cfg.metric} {value:.4f}")

            pred, _imp = train_run(df, features, folds, spec, seed, tcfg, on_fold=on_fold)
            scores.append(_score(pred, cfg, tcfg.slippage_pct))
        if any(np.isnan(s.get(cfg.metric, np.nan)) for s in scores):
            # Only happens when a model makes no split at all (e.g. min_split_gain above every
            # split's gain): constant predictions have no IC. A bad trial, not a failed one.
            self.log.info("Trial %d: constant predictions (no splits), pruned", trial.number)
            raise optuna.TrialPruned("constant predictions: the model made no splits")
        with np.errstate(all="ignore"):
            mean = {m: float(np.nanmean([s.get(m, np.nan) for s in scores])) for m in scores[0]}
        for m, v in mean.items():
            trial.set_user_attr(m, v)
        trial.set_user_attr("fold_" + cfg.metric, fold_scores)
        if grades is not None:
            trial.set_user_attr("rank_grades", grades)
        self.log.info("Trial %d: %s %.4f | IC/date %.4f%s", trial.number, cfg.metric, mean[cfg.metric],
                      mean.get("ic_mean", float("nan")),
                      f" | H-L {mean['hl_avg']:.2f}%" if "hl_avg" in mean else "")
        return mean[cfg.metric]

    def run(self) -> Tuple[Dict[str, Any], optuna.Study]:
        cfg, tcfg = self.cfg, self.train_cfg
        df, features = load_dataset(tcfg)
        start, end = df.attrs["period"]
        folds = build_folds(start, end, tcfg.validation_method, tcfg.folds, tcfg.training_years, tcfg.gap_weeks)
        self.log.info("Tuning %s on %s: %d rows, %d features, %s to %s, %d folds, holdouts %s to %s; metric %s",
                      cfg.objective, tcfg.data_path, len(df), len(features), start.date(), end.date(), len(folds),
                      folds[0].holdout_start.date(), folds[-1].holdout_end.date(), cfg.metric)
        if cfg.ranking:
            self.log.info("Ranking objective: one query per date, TARGET cut into %s grades per date",
                          "tuned" if "rank_grades" in self.space else tcfg.rank_grades)

        fp = _fingerprint(cfg, tcfg, len(features))
        pruner = (optuna.pruners.MedianPruner(n_startup_trials=cfg.prune_startup_trials,
                                              n_warmup_steps=max(0, cfg.prune_warmup_folds - 1))
                  if cfg.enable_pruning else optuna.pruners.NopPruner())
        study = optuna.create_study(study_name=cfg.study_name, direction="maximize", storage=self._storage(),
                                    load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=cfg.sampler_seed),
                                    pruner=pruner)
        old = study.user_attrs.get("setup")
        if old is None and len(study.trials):
            raise ValueError(f"Study {cfg.study_name!r} exists but wasn't made by this mode; use a new study_name")
        if old is not None and old != fp:
            raise ValueError(f"Study {cfg.study_name!r} was run with a different data, folds, objective or metric "
                             f"setup; its trials aren't comparable. Use a new study_name.")
        study.set_user_attr("setup", fp)
        study.set_user_attr("objective", cfg.objective)
        if len(study.trials):
            self.log.info("Resuming study %s (%d trials so far)", cfg.study_name, len(study.trials))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(lambda t: self._objective(t, df, features, folds), n_trials=cfg.n_trials,
                       timeout=cfg.timeout, catch=())
        return self._write_results(study, df, features, folds)

    # ------------------------------------------------------------------ outputs
    def best_model(self, trial: optuna.trial.FrozenTrial) -> Dict[str, Any]:
        params = {k: v for k, v in trial.params.items() if k != "rank_grades"}
        params = {**params, **self.cfg.fixed_params, "objective": self.cfg.objective}
        if params.get("subsample", 1.0) < 1.0:
            params.setdefault("subsample_freq", 1)
        params = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in params.items()}
        model = {"name": f"{self.cfg.objective} optuna {self.cfg.study_name} #{trial.number}", "params": params}
        if self.cfg.ranking:
            model["rank_grades"] = trial.params.get("rank_grades", self.train_cfg.rank_grades)
        return model

    def eval_holdouts(self, tuning_period) -> Tuple[pd.Timestamp, pd.Timestamp]:
        """First and last holdout date of the train tool run on the original train config
        (without train_overrides), i.e. what best_train_config.json is checked on."""
        base = load_config(self.cfg.train_config)
        start = pd.Timestamp(base.dataset_start) if base.dataset_start else None
        end = pd.Timestamp(base.dataset_end) if base.dataset_end else None
        if start is None or end is None:
            if base.data_path == self.train_cfg.data_path and not {"dataset_start", "dataset_end"} & set(
                    self.cfg.train_overrides):
                start, end = start or tuning_period[0], end or tuning_period[1]
            else:
                dates = pd.to_datetime(read_table(base.data_path, columns=[base.date_col])[base.date_col])
                start, end = start or dates.min(), end or dates.max()
        f = build_folds(start, end, base.validation_method, base.folds, base.training_years, base.gap_weeks)
        return f[0].holdout_start, f[-1].holdout_end

    def _write_results(self, study: optuna.Study, df, features, folds):
        cfg = self.cfg
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not done:
            raise RuntimeError("No trial completed")
        best = study.best_trial
        model = self.best_model(best)

        # Train config to check the best model on the train tool's own (untuned) holdouts,
        # next to the models already in it.
        with open(cfg.train_config, "r", encoding="utf-8") as handle:
            base = json.load(handle)
        tune_lo, tune_hi = folds[0].holdout_start, folds[-1].holdout_end
        eval_lo, eval_hi = self.eval_holdouts(df.attrs["period"])
        overlap = eval_lo < tune_hi and tune_lo < eval_hi
        if overlap:
            check = (f"WARNING: these holdouts ({eval_lo.date()} to {eval_hi.date()}) overlap the tuning holdouts "
                     f"({tune_lo.date()} to {tune_hi.date()}), so the hyperparameters were picked on them: "
                     "expect these scores to be optimistic.")
        else:
            check = (f"These holdouts ({eval_lo.date()} to {eval_hi.date()}) were not used for tuning "
                     f"(tuning holdouts {tune_lo.date()} to {tune_hi.date()}).")
        base["_comment"] = (f"Optuna study {cfg.study_name} best trial #{best.number} ({cfg.metric} "
                            f"{best.value:.4f} on the tuning folds), added to {cfg.train_config}. " + check)
        base["output_dir"] = os.path.join(cfg.output_dir, "best_eval")
        base["models"] = [m for m in base.get("models", []) if m.get("name") != model["name"]] + [model]
        best_cfg_path = os.path.join(cfg.output_dir, "best_train_config.json")
        with open(best_cfg_path, "w", encoding="utf-8") as handle:
            json.dump(base, handle, indent=2)

        trials = []
        for t in study.trials:
            trials.append({"number": t.number, "value": t.value, "params": t.params, "state": t.state.name,
                           "metrics": {k: t.user_attrs.get(k) for k in EXTRA_METRICS if k in t.user_attrs},
                           "fold_values": t.user_attrs.get("fold_" + cfg.metric)})
        trials_sorted = sorted([t for t in trials if t["value"] is not None], key=lambda t: t["value"], reverse=True)
        tcfg = self.train_cfg
        results = {
            "config": {**asdict(cfg), "storage_path": self._storage().replace("sqlite:///", "")},
            "metadata": {"target_kind": "ranking" if cfg.ranking else "numeric", "objective": cfg.objective},
            "study": {
                "study_name": study.study_name, "direction": "maximize", "metric": cfg.metric,
                "metric_description": METRICS[cfg.metric], "n_trials": len(study.trials),
                "n_complete": len(done),
                "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
                "best_value": best.value, "baseline_value": None, "best_params": best.params,
                "best_model": model, "best_train_config": best_cfg_path,
                "tuning_holdouts": [str(tune_lo.date()), str(tune_hi.date())],
                "eval_holdouts": [str(eval_lo.date()), str(eval_hi.date())],
                "eval_overlaps_tuning": overlap,
            },
            "dataset": {"rows": int(len(df)), "columns": len(features), "data_path": tcfg.data_path,
                        "period": [str(df.attrs["period"][0].date()), str(df.attrs["period"][1].date())],
                        "folds": [{"fold": f.fold, "train": f"{f.train_start.date()} to {f.train_end.date()}",
                                   "holdout": f"{f.holdout_start.date()} to {f.holdout_end.date()}"} for f in folds]},
            "trials": trials_sorted,
        }
        dump_json(os.path.join(cfg.output_dir, "results.json"), results)
        self.log.info("Best trial #%d: %s %.4f. Train tool config with it: %s", best.number, cfg.metric,
                      best.value, best_cfg_path)
        (self.log.warning if overlap else self.log.info)(check)
        return results, study
