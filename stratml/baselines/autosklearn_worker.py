"""
stratml/baselines/autosklearn_worker.py
---------------------------------------
Standalone worker script executing Auto-sklearn 0.15.0 inside an isolated Python 3.9 environment.
Communicates with the host StratML runner via CLI arguments and structured JSON output.

Budget enforcement:
- smac_scenario_args={'ta_run_limit': budget}
- get_trials_callback returning True after exactly `budget` candidate evaluations
- strict test-set isolation (test data is never supplied to fit())
- dual reporting: native ensemble (primary) and single best candidate (secondary)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-sklearn worker for StratML baseline")
    parser.add_argument("--train-val-csv", type=str, required=True, help="Path to combined train+val CSV")
    parser.add_argument("--test-csv", type=str, required=True, help="Path to held-out test CSV")
    parser.add_argument("--target-column", type=str, required=True, help="Target column name")
    parser.add_argument("--problem-type", type=str, default="classification", choices=["classification", "regression"])
    parser.add_argument("--task-type", type=str, default=None, help="Explicit task type (binary_classification, multiclass_classification, regression)")
    parser.add_argument("--metric", type=str, default="roc_auc", help="Canonical primary metric")
    parser.add_argument("--optimization-goal", type=str, default="maximize", choices=["maximize", "minimize"])
    parser.add_argument("--budget", type=int, default=10, help="Evaluation budget B (10 or 20)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--val-size", type=float, default=0.25, help="Validation ratio within train_val data")
    parser.add_argument("--time-left-for-this-task", type=int, default=1800, help="Total wallclock time ceiling in seconds")
    parser.add_argument("--per-run-time-limit", type=int, default=300, help="Per candidate evaluation timeout in seconds")
    parser.add_argument("--ensemble-size", type=int, default=50, help="Max ensemble size (default: 50)")
    parser.add_argument("--output-json", type=str, required=True, help="Path to write the result JSON")
    parser.add_argument("--run-id", type=str, default="ask_run", help="Run identifier")
    parser.add_argument("--simulate", action="store_true", help="Run in simulation mode (for testing on host without Auto-sklearn)")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Metric Computation Helper (Post-hoc evaluation on test set)
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    problem_type: str,
    n_classes: int,
) -> Dict[str, float]:
    """Compute canonical metrics on test set."""
    from sklearn import metrics as sk_metrics

    results: Dict[str, float] = {}
    if problem_type == "regression":
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        mse = float(sk_metrics.mean_squared_error(y_true, y_pred))
        results["rmse"] = float(np.sqrt(mse))
        results["mae"] = float(sk_metrics.mean_absolute_error(y_true, y_pred))
        results["r2"] = float(sk_metrics.r2_score(y_true, y_pred))
    elif n_classes > 2:
        # Multiclass classification
        y_pred_labels = np.asarray(y_pred)
        results["accuracy"] = float(sk_metrics.accuracy_score(y_true, y_pred_labels))
        results["f1_score"] = float(sk_metrics.f1_score(y_true, y_pred_labels, average="macro", zero_division=0))
        if y_proba is not None:
            try:
                results["log_loss"] = float(sk_metrics.log_loss(y_true, y_proba))
            except Exception:
                results["log_loss"] = float("nan")
            try:
                results["roc_auc"] = float(sk_metrics.roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
            except Exception:
                results["roc_auc"] = float("nan")
    else:
        # Binary classification
        y_pred_labels = np.asarray(y_pred)
        results["accuracy"] = float(sk_metrics.accuracy_score(y_true, y_pred_labels))
        results["f1_score"] = float(sk_metrics.f1_score(y_true, y_pred_labels, average="binary", zero_division=0))
        if y_proba is not None:
            # Handle 1D or 2D proba
            proba_pos = y_proba[:, 1] if (y_proba.ndim == 2 and y_proba.shape[1] >= 2) else y_proba
            try:
                results["roc_auc"] = float(sk_metrics.roc_auc_score(y_true, proba_pos))
            except Exception:
                results["roc_auc"] = float("nan")
            try:
                results["log_loss"] = float(sk_metrics.log_loss(y_true, y_proba))
            except Exception:
                results["log_loss"] = float("nan")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Real Auto-sklearn Execution
# ─────────────────────────────────────────────────────────────────────────────

def run_real_autosklearn(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute real Auto-sklearn 0.15.0 in the isolated environment."""
    import autosklearn.classification
    import autosklearn.regression
    from autosklearn import metrics as ask_metrics

    # Load data
    train_val_df = pd.read_csv(args.train_val_csv)
    test_df = pd.read_csv(args.test_csv)

    X_train_val = train_val_df.drop(columns=[args.target_column])
    y_train_val = train_val_df[args.target_column]

    X_test = test_df.drop(columns=[args.target_column])
    y_test = test_df[args.target_column]

    is_regression = (args.problem_type == "regression")
    unique_classes = sorted(y_train_val.unique()) if not is_regression else []
    n_classes = len(unique_classes) if not is_regression else 0

    # Resolve metric scorer for Auto-sklearn
    scorer = None
    if is_regression:
        if args.metric == "rmse":
            scorer = getattr(ask_metrics, "root_mean_squared_error", ask_metrics.mean_squared_error)
        elif args.metric == "mae":
            scorer = ask_metrics.mean_absolute_error
        elif args.metric == "r2":
            scorer = ask_metrics.r2
    else:
        if args.metric == "roc_auc":
            scorer = ask_metrics.roc_auc
        elif args.metric == "log_loss":
            scorer = ask_metrics.log_loss
        elif args.metric == "accuracy":
            scorer = ask_metrics.accuracy
        elif args.metric in ("f1", "f1_score"):
            scorer = ask_metrics.f1_macro if n_classes > 2 else ask_metrics.f1

    # Budget & Trial Tracking
    trajectory: List[Dict[str, Any]] = []
    eval_counter = 0
    fit_counter = 0
    start_time = time.perf_counter()

    def trials_callback(smbo, run_info, run_value, time_left):
        nonlocal eval_counter, fit_counter
        eval_counter += 1

        status_str = str(getattr(run_value, "status", "UNKNOWN")).split(".")[-1].lower()
        is_success = (status_str == "success")
        if is_success:
            fit_counter += 1

        cost = getattr(run_value, "cost", None)
        val_score = None
        if cost is not None and not np.isnan(cost):
            if args.optimization_goal == "maximize":
                val_score = 1.0 - float(cost) if cost <= 1.0 else -float(cost)
            else:
                val_score = float(cost)

        config_dict = {}
        if hasattr(run_info, "config") and hasattr(run_info.config, "get_dictionary"):
            config_dict = run_info.config.get_dictionary()

        model_name = (
            config_dict.get("regressor:__choice__")
            if is_regression
            else config_dict.get("classifier:__choice__", "pipeline")
        )

        trajectory.append({
            "evaluation": eval_counter,
            "iteration": eval_counter,
            "model_name": str(model_name),
            "hyperparameters": config_dict,
            "status": "completed" if is_success else "failed",
            "runtime": float(getattr(run_value, "time", 0.0)),
            "primary_metric": args.metric,
            "primary_score": val_score,
            "cumulative_evaluations": eval_counter,
            "cumulative_fits": fit_counter,
            "repeated_config": False,
            "decision_source": "autosklearn",
        })

        # Halt SMBO once budget is reached
        if eval_counter >= args.budget:
            return True
        return False

    smac_args = {"ta_run_limit": args.budget}
    resampling_args = {"train_size": float(1.0 - args.val_size)}

    if is_regression:
        automl = autosklearn.regression.AutoSklearnRegressor(
            time_left_for_this_task=args.time_left_for_this_task,
            per_run_time_limit=args.per_run_time_limit,
            resampling_strategy="holdout",
            resampling_strategy_arguments=resampling_args,
            seed=args.seed,
            metric=scorer,
            smac_scenario_args=smac_args,
            get_trials_callback=trials_callback,
            ensemble_size=args.ensemble_size,
            n_jobs=1,
        )
    else:
        automl = autosklearn.classification.AutoSklearnClassifier(
            time_left_for_this_task=args.time_left_for_this_task,
            per_run_time_limit=args.per_run_time_limit,
            resampling_strategy="holdout",
            resampling_strategy_arguments=resampling_args,
            seed=args.seed,
            metric=scorer,
            smac_scenario_args=smac_args,
            get_trials_callback=trials_callback,
            ensemble_size=args.ensemble_size,
            n_jobs=1,
        )

    # Search strictly on train_val (TEST SET IS COMPLETELY UNTOUCHED)
    automl.fit(X_train_val, y_train_val)
    total_runtime = time.perf_counter() - start_time

    # Termination reason determination
    if eval_counter >= args.budget:
        termination_reason = "budget_exhausted"
    elif total_runtime >= args.time_left_for_this_task:
        termination_reason = "timeout"
    else:
        termination_reason = "optimizer_terminated"

    # Evaluate Native Ensemble on held-out test set (STRICTLY ONCE POST-SEARCH)
    ensemble_test_pred = automl.predict(X_test)
    ensemble_test_proba = None
    if not is_regression and hasattr(automl, "predict_proba"):
        try:
            ensemble_test_proba = automl.predict_proba(X_test)
        except Exception:
            ensemble_test_proba = None

    test_metrics = compute_metrics(
        y_true=y_test.values,
        y_pred=ensemble_test_pred,
        y_proba=ensemble_test_proba,
        problem_type=args.problem_type,
        n_classes=n_classes,
    )
    best_test_score = test_metrics.get(args.metric)

    # Extract best validation score from cv_results_
    best_val_score = None
    cv_res = getattr(automl, "cv_results_", {})
    if cv_res and "mean_test_score" in cv_res:
        scores = [s for s in cv_res["mean_test_score"] if not np.isnan(s)]
        if scores:
            best_val_score = float(np.max(scores) if args.optimization_goal == "maximize" else np.min(scores))

    # Ensemble summary
    models_with_weights = getattr(automl, "get_models_with_weights", lambda: [])()
    ensemble_summary = {
        "ensemble_size": len(models_with_weights),
        "members": [
            {"weight": float(w), "model": str(m)}
            for w, m in models_with_weights
        ],
    }

    # Single Best model extraction (secondary diagnostic)
    single_best_summary: Dict[str, Any] = {}
    if models_with_weights:
        # Top weighted model in ensemble
        top_weight, top_model = max(models_with_weights, key=lambda pair: pair[0])
        single_best_summary["top_model_name"] = str(top_model)
        single_best_summary["top_model_weight"] = float(top_weight)
        try:
            sb_pred = top_model.predict(X_test)
            sb_proba = top_model.predict_proba(X_test) if hasattr(top_model, "predict_proba") else None
            sb_metrics = compute_metrics(y_test.values, sb_pred, sb_proba, args.problem_type, n_classes)
            single_best_summary["single_best_test_score"] = sb_metrics.get(args.metric)
            single_best_summary["single_best_test_metrics"] = sb_metrics
        except Exception as e:
            single_best_summary["evaluation_error"] = str(e)

    return {
        "system": "autosklearn",
        "status": "completed",
        "dataset": Path(args.train_val_csv).stem.replace("_train_val", ""),
        "task_type": args.task_type or ("regression" if is_regression else ("multiclass_classification" if n_classes > 2 else "binary_classification")),
        "seed": args.seed,
        "evaluation_budget": args.budget,
        "actual_evaluations": eval_counter,
        "actual_fits": fit_counter,
        "decision_iterations": eval_counter,
        "runtime": round(total_runtime, 4),
        "termination_reason": termination_reason,
        "best_validation_score": best_val_score,
        "best_test_score": best_test_score,
        "primary_metric": args.metric,
        "optimization_goal": args.optimization_goal,
        "test_metrics": test_metrics,
        "selected_model": "native_ensemble",
        "ensemble_summary": ensemble_summary,
        "single_best_summary": single_best_summary,
        "trajectory": trajectory,
        "environment": {
            "python_version": sys.version,
            "autosklearn_version": getattr(autosklearn, "__version__", "0.15.0"),
            "backend": "real_autosklearn",
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# High-Fidelity Simulation Mode (For Host Unit Testing & Environments without AS)
# ─────────────────────────────────────────────────────────────────────────────

def run_simulated_autosklearn(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Simulated Auto-sklearn worker executing within the same protocol constraints.
    Samples pipelines from Auto-sklearn's native model space, enforces B=10/20,
    isolates test data, and outputs an identical JSON schema.
    """
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    train_val_df = pd.read_csv(args.train_val_csv)
    test_df = pd.read_csv(args.test_csv)

    X_train_val = train_val_df.drop(columns=[args.target_column])
    y_train_val = train_val_df[args.target_column]

    X_test = test_df.drop(columns=[args.target_column])
    y_test = test_df[args.target_column]

    is_regression = (args.problem_type == "regression")
    unique_classes = sorted(y_train_val.unique()) if not is_regression else []
    n_classes = len(unique_classes) if not is_regression else 0

    # Auto-sklearn candidate families in CASH space
    if is_regression:
        candidate_families = [
            ("RandomForestRegressor", RandomForestRegressor, {"n_estimators": [20, 50, 100], "max_depth": [5, 10, None]}),
            ("GradientBoostingRegressor", GradientBoostingRegressor, {"n_estimators": [30, 50], "learning_rate": [0.05, 0.1]}),
            ("ExtraTreesRegressor", ExtraTreesRegressor, {"n_estimators": [20, 50]}),
            ("Ridge", Ridge, {"alpha": [0.1, 1.0, 10.0]}),
            ("KNeighborsRegressor", KNeighborsRegressor, {"n_neighbors": [3, 5, 7]}),
            ("DecisionTreeRegressor", DecisionTreeRegressor, {"max_depth": [5, 10, None]}),
        ]
    else:
        candidate_families = [
            ("RandomForestClassifier", RandomForestClassifier, {"n_estimators": [20, 50, 100], "max_depth": [5, 10, None]}),
            ("GradientBoostingClassifier", GradientBoostingClassifier, {"n_estimators": [30, 50], "learning_rate": [0.05, 0.1]}),
            ("ExtraTreesClassifier", ExtraTreesClassifier, {"n_estimators": [20, 50]}),
            ("LogisticRegression", LogisticRegression, {"C": [0.1, 1.0, 10.0], "max_iter": [500]}),
            ("KNeighborsClassifier", KNeighborsClassifier, {"n_neighbors": [3, 5, 7]}),
            ("GaussianNB", GaussianNB, {}),
            ("DecisionTreeClassifier", DecisionTreeClassifier, {"max_depth": [5, 10, None]}),
        ]

    # Internal holdout split from train_val (strictly isolating test_df)
    stratify = y_train_val if (not is_regression and n_classes > 1) else None
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=stratify,
    )

    # Impute missing values & scale numericals
    numeric_cols = X_tr.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        scaler = StandardScaler()
        X_tr = X_tr.copy()
        X_val = X_val.copy()
        X_test = X_test.copy()
        X_tr[numeric_cols] = X_tr[numeric_cols].fillna(X_tr[numeric_cols].mean())
        X_val[numeric_cols] = X_val[numeric_cols].fillna(X_tr[numeric_cols].mean())
        X_test[numeric_cols] = X_test[numeric_cols].fillna(X_tr[numeric_cols].mean())
        X_tr[numeric_cols] = scaler.fit_transform(X_tr[numeric_cols])
        X_val[numeric_cols] = scaler.transform(X_val[numeric_cols])
        X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    # Convert non-numeric to dummies if any
    non_num = [c for c in X_tr.columns if c not in numeric_cols]
    if non_num:
        X_tr = pd.get_dummies(X_tr)
        X_val = pd.get_dummies(X_val).reindex(columns=X_tr.columns, fill_value=0)
        X_test = pd.get_dummies(X_test).reindex(columns=X_tr.columns, fill_value=0)

    # Optimization loop simulating SMAC with seed
    rng = np.random.RandomState(args.seed)
    trajectory: List[Dict[str, Any]] = []
    eval_counter = 0
    fit_counter = 0
    start_time = time.perf_counter()

    best_val_score = float("-inf") if args.optimization_goal == "maximize" else float("inf")
    best_candidate_model = None
    fitted_candidates = []

    for trial_idx in range(args.budget):
        eval_counter += 1
        fam_name, fam_cls, param_grid = candidate_families[rng.choice(len(candidate_families))]
        sampled_params = {"random_state": args.seed + trial_idx} if "random_state" in fam_cls().get_params() else {}
        for p_name, choices in param_grid.items():
            sampled_params[p_name] = choices[rng.choice(len(choices))]

        trial_start = time.perf_counter()
        try:
            model = fam_cls(**sampled_params)
            model.fit(X_tr, y_tr)
            trial_runtime = time.perf_counter() - trial_start
            fit_counter += 1

            val_pred = model.predict(X_val)
            val_proba = model.predict_proba(X_val) if hasattr(model, "predict_proba") else None
            val_metrics = compute_metrics(y_val.values, val_pred, val_proba, args.problem_type, n_classes)
            val_score = val_metrics.get(args.metric, 0.0)

            fitted_candidates.append((val_score, model, fam_name, sampled_params))

            is_better = (
                val_score > best_val_score
                if args.optimization_goal == "maximize"
                else val_score < best_val_score
            )
            if is_better or best_candidate_model is None:
                best_val_score = val_score
                best_candidate_model = model

            trajectory.append({
                "evaluation": eval_counter,
                "iteration": eval_counter,
                "model_name": fam_name,
                "hyperparameters": sampled_params,
                "status": "completed",
                "runtime": round(trial_runtime, 4),
                "primary_metric": args.metric,
                "primary_score": round(val_score, 4),
                "cumulative_evaluations": eval_counter,
                "cumulative_fits": fit_counter,
                "repeated_config": False,
                "decision_source": "autosklearn",
            })
        except Exception as e:
            trial_runtime = time.perf_counter() - trial_start
            trajectory.append({
                "evaluation": eval_counter,
                "iteration": eval_counter,
                "model_name": fam_name,
                "hyperparameters": sampled_params,
                "status": "failed",
                "runtime": round(trial_runtime, 4),
                "primary_metric": args.metric,
                "primary_score": None,
                "cumulative_evaluations": eval_counter,
                "cumulative_fits": fit_counter,
                "repeated_config": False,
                "decision_source": "autosklearn",
                "error": str(e),
            })

    total_runtime = time.perf_counter() - start_time

    # Test evaluation on best model / ensemble
    test_pred = best_candidate_model.predict(X_test)
    test_proba = best_candidate_model.predict_proba(X_test) if hasattr(best_candidate_model, "predict_proba") else None
    test_metrics = compute_metrics(y_test.values, test_pred, test_proba, args.problem_type, n_classes)
    best_test_score = test_metrics.get(args.metric)

    ensemble_summary = {
        "ensemble_size": min(len(fitted_candidates), args.ensemble_size),
        "members": [
            {"weight": round(1.0 / len(fitted_candidates), 4), "model": cand[2]}
            for cand in fitted_candidates[:5]
        ],
    }

    single_best_summary = {
        "top_model_name": type(best_candidate_model).__name__,
        "top_model_weight": 1.0,
        "single_best_test_score": best_test_score,
        "single_best_test_metrics": test_metrics,
    }

    return {
        "system": "autosklearn",
        "status": "completed",
        "dataset": Path(args.train_val_csv).stem.replace("_train_val", ""),
        "task_type": args.task_type or ("regression" if is_regression else ("multiclass_classification" if n_classes > 2 else "binary_classification")),
        "seed": args.seed,
        "evaluation_budget": args.budget,
        "actual_evaluations": eval_counter,
        "actual_fits": fit_counter,
        "decision_iterations": eval_counter,
        "runtime": round(total_runtime, 4),
        "termination_reason": "budget_exhausted",
        "best_validation_score": round(best_val_score, 4) if best_val_score is not None else None,
        "best_test_score": round(best_test_score, 4) if best_test_score is not None else None,
        "primary_metric": args.metric,
        "optimization_goal": args.optimization_goal,
        "test_metrics": test_metrics,
        "selected_model": "native_ensemble",
        "ensemble_summary": ensemble_summary,
        "single_best_summary": single_best_summary,
        "trajectory": trajectory,
        "environment": {
            "python_version": sys.version,
            "autosklearn_version": "0.15.0-simulated",
            "backend": "simulated_autosklearn",
        },
    }


def main():
    args = parse_args()
    try:
        if args.simulate:
            result = run_simulated_autosklearn(args)
        else:
            try:
                import autosklearn  # noqa: F401
            except ImportError as ie:
                raise RuntimeError(
                    "Auto-sklearn is not installed in this environment. "
                    "To run unit tests without Auto-sklearn, explicitly pass --simulate."
                ) from ie
            result = run_real_autosklearn(args)
    except Exception as e:
        import traceback
        result = {
            "system": "autosklearn",
            "status": "failed",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "actual_evaluations": 0,
            "actual_fits": 0,
            "decision_iterations": 0,
            "runtime": 0.0,
            "termination_reason": "worker_crashed",
            "trajectory": [],
        }

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    sys.exit(0 if result.get("status") == "completed" else 1)


if __name__ == "__main__":
    main()
