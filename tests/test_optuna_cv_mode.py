"""Optuna fold-based mode (config with "train_config"): ranking objectives on train tool folds."""
import json

import numpy as np
import pandas as pd
import pytest

from optuna_tool.cli import main as optuna_main
from optuna_tool.cv_mode import CVTuner, load_cv_config, search_space
from train_tool.config import load_config


def _setup(tmp_path, with_ret=True):
    rng = np.random.default_rng(3)
    parts = []
    for d in pd.date_range("2008-01-05", "2020-12-26", freq="W-SAT"):
        x = rng.normal(size=(40, 3))
        part = pd.DataFrame({"Date": d.strftime("%Y-%m-%d"), "P123 ID": range(40), "Ticker": "T",
                             "good": x[:, 0], "n1": x[:, 1], "n2": x[:, 2],
                             "TARGET": x[:, 0] * 0.5 + rng.normal(size=40)})
        if with_ret:
            part["ret"] = (0.01 * x[:, 0] + rng.normal(scale=0.02, size=40)) * 100
        parts.append(part)
    data = tmp_path / "d.csv"
    pd.concat(parts).sample(frac=1.0, random_state=1).to_csv(data, index=False)
    train = {"data_path": str(data), "output_dir": str(tmp_path / "train_out"), "n_jobs": 1,
             "validation": {"method": "rolling", "folds": 3, "training_years": 6, "gap_weeks": 20},
             "runs": 1, "quantiles": 5,
             "models": [{"name": "reg", "params": {"n_estimators": 20, "num_leaves": 8}}]}
    if with_ret:
        train["returns_col"] = "ret"
    (tmp_path / "train.json").write_text(json.dumps(train))
    tune = {"train_config": str(tmp_path / "train.json"), "output_dir": str(tmp_path / "opt"),
            "study_name": "t1", "objective": "rank_xendcg", "metric": "ic_mean", "quantiles": 5,
            "train_overrides": {"dataset_end": "2018-12-31", "training_years": 5},
            "n_trials": 4, "prune_startup_trials": 2,
            "param_ranges": {"n_estimators": {"min": 10, "max": 30}, "num_leaves": {"min": 4, "max": 12},
                             "min_child_samples": {"min": 5, "max": 50}, "rank_grades": {"min": 3, "max": 6}}}
    (tmp_path / "tune.json").write_text(json.dumps(tune))
    return tmp_path / "tune.json"


def test_search_space():
    cfg = load_cv_config({"train_config": "x", "output_dir": "o", "study_name": "s",
                          "fixed_params": {"subsample": 0.7, "subsample_freq": 5},
                          "param_ranges": {"num_leaves": {"min": 10, "max": 20}, "max_bin": {"min": 63, "max": 255}}})
    space = search_space(cfg)
    assert "subsample" not in space and "rank_grades" in space
    assert space["num_leaves"][:2] == (10, 20) and space["max_bin"][2] == "int"
    reg = load_cv_config({"train_config": "x", "output_dir": "o", "study_name": "s", "objective": "regression"})
    assert "rank_grades" not in search_space(reg)
    with pytest.raises(ValueError, match="only applies to ranking"):
        search_space(load_cv_config({"train_config": "x", "output_dir": "o", "study_name": "s",
                                     "objective": "regression", "param_ranges": {"rank_grades": {"min": 3, "max": 5}}}))
    with pytest.raises(ValueError, match="within 2..31"):
        search_space(load_cv_config({"train_config": "x", "output_dir": "o", "study_name": "s",
                                     "param_ranges": {"rank_grades": {"min": 0, "max": 10}}}))
    with pytest.raises(ValueError, match="metric must be"):
        load_cv_config({"train_config": "x", "output_dir": "o", "study_name": "s", "metric": "rmse"})


def test_cv_mode_end_to_end(tmp_path):
    optuna_main(["--config", str(_setup(tmp_path))])
    res = json.loads((tmp_path / "opt" / "results.json").read_text())
    st = res["study"]
    assert st["n_trials"] == 4 and st["metric"] == "ic_mean" and st["best_value"] > 0.2
    # tuning used the overridden, earlier period and fewer training years
    assert res["dataset"]["period"][1] <= "2018-12-31"
    best = [t for t in res["trials"] if t["state"] == "COMPLETE"][0]
    assert best["metrics"]["ic_mean"] == pytest.approx(best["value"])
    assert "hl_avg" in best["metrics"] and len(best["fold_values"]) == 3
    assert 3 <= st["best_model"]["rank_grades"] <= 6
    # best_train_config: the original train config (its own holdouts) + the tuned model
    cfg = load_config(st["best_train_config"])
    assert [m.name for m in cfg.models][0] == "reg" and cfg.models[1].is_ranking
    assert cfg.dataset_end is None and cfg.training_years == 6
    assert cfg.grades_for(cfg.models[1]) == st["best_model"]["rank_grades"]
    page = (tmp_path / "opt" / "report.html").read_text()
    assert "IC/date" in page and "best_train_config.json" in page


def test_resume_and_changed_setup(tmp_path):
    path = _setup(tmp_path)
    optuna_main(["--config", str(path), "--trials", "2"])
    optuna_main(["--config", str(path), "--trials", "1"])  # same setup: resumes
    assert json.loads((tmp_path / "opt" / "results.json").read_text())["study"]["n_trials"] == 3
    tune = json.loads(path.read_text())
    tune["metric"] = "tgt_hl"
    path.write_text(json.dumps(tune))
    with pytest.raises(ValueError, match="different data"):
        optuna_main(["--config", str(path), "--trials", "1"])


def test_regression_objective_and_portfolio_metric(tmp_path):
    path = _setup(tmp_path)
    tune = json.loads(path.read_text())
    tune.update(objective="regression", metric="hl_avg", study_name="reg")
    tune["param_ranges"].pop("rank_grades")
    path.write_text(json.dumps(tune))
    optuna_main(["--config", str(path), "--trials", "2"])
    st = json.loads((tmp_path / "opt" / "results.json").read_text())["study"]
    assert "rank_grades" not in st["best_model"] and st["best_model"]["params"]["objective"] == "regression"


def test_portfolio_metric_needs_returns(tmp_path):
    path = _setup(tmp_path, with_ret=False)
    tune = json.loads(path.read_text())
    tune["metric"] = "hl_avg"
    with pytest.raises(ValueError, match="needs returns_col"):
        CVTuner(load_cv_config(tune))


def test_pruning_reports_per_fold(tmp_path):
    path = _setup(tmp_path)
    tune = json.loads(path.read_text())
    tune.update(prune_startup_trials=1, prune_warmup_folds=1, study_name="prune")
    tune["param_ranges"]["n_estimators"] = {"min": 2, "max": 30}
    path.write_text(json.dumps(tune))
    optuna_main(["--config", str(path), "--trials", "8"])
    import optuna
    study = optuna.load_study(study_name="prune", storage=f"sqlite:///{tmp_path / 'opt' / 'study.db'}")
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    assert all(len(t.intermediate_values) == 3 for t in done)  # one report per fold


def test_constant_model_is_pruned_not_failed(tmp_path):
    path = _setup(tmp_path)
    tune = json.loads(path.read_text())
    tune.update(study_name="const", fixed_params={"min_split_gain": 1e6})
    path.write_text(json.dumps(tune))
    import optuna
    with pytest.raises(RuntimeError, match="No trial completed"):
        optuna_main(["--config", str(path), "--trials", "2"])
    study = optuna.load_study(study_name="const", storage=f"sqlite:///{tmp_path / 'opt' / 'study.db'}")
    assert [t.state.name for t in study.trials] == ["PRUNED", "PRUNED"]


@pytest.mark.parametrize("overrides, overlap", [
    ({}, True),  # tune on the train tool's own folds
    ({"dataset_end": "2014-05-01", "training_years": 4}, False),  # tuning ends before its first holdout
])
def test_best_config_flags_overlap_with_tuning(tmp_path, overrides, overlap):
    path = _setup(tmp_path)
    tune = json.loads(path.read_text())
    tune["train_overrides"] = overrides
    path.write_text(json.dumps(tune))
    optuna_main(["--config", str(path), "--trials", "1"])
    st = json.loads((tmp_path / "opt" / "results.json").read_text())["study"]
    assert st["eval_overlaps_tuning"] is overlap
    assert st["eval_holdouts"][0] > "2014-05-01"  # train tool's first holdout (6 y training + gap)
    comment = json.loads(open(st["best_train_config"]).read())["_comment"]
    assert ("WARNING" in comment) is overlap
    assert ("optimistic" in (tmp_path / "opt" / "report.html").read_text()) is overlap


def test_ranking_does_not_search_min_split_gain_by_default():
    base = {"train_config": "x", "output_dir": "o", "study_name": "s"}
    assert "min_split_gain" not in search_space(load_cv_config(base))
    assert "min_split_gain" in search_space(load_cv_config({**base, "objective": "regression"}))
    asked = load_cv_config({**base, "param_ranges": {"min_split_gain": {"min": 0.0, "max": 0.01}}})
    assert search_space(asked)["min_split_gain"][:2] == (0.0, 0.01)
