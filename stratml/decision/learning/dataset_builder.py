"""
dataset_builder.py
------------------
Decision/Learning — Decision Dataset Builder.

Appends one row per decision cycle to:
  - outputs/<run_id>/decision_logs/decision_dataset.csv  (run-specific, set by DecisionEngine)
  - runs/decision_logs/decision_dataset.csv              (unified, always written)

observed_gain is backfilled by backfill_last_gain() when the next ExperimentResult arrives.
"""

from __future__ import annotations

import csv
from pathlib import Path

from stratml.core.schemas import CandidateAction, StateObject

# Run-specific path — overridden by DecisionEngine.__init__
_DATASET_PATH = Path("runs/decision_logs/decision_dataset.csv")

# Unified path — accumulates across all runs for value model training (or None for isolated runs)
_UNIFIED_PATH: Path | None = Path("runs/decision_logs/decision_dataset.csv")

_COLUMNS = [
    "dataset_id",
    "dataset_fingerprint",
    "run_id",
    "seed",
    "condition",
    "experience_mode",
    "timestamp",
    "experiment_id",
    "iteration",
    "primary_metric",
    "best_score",
    "improvement_rate",
    "slope",
    "volatility",
    "steps_since_improvement",
    "trend",
    "underfitting",
    "overfitting",
    "well_fitted",
    "converged",
    "stagnating",
    "num_samples",
    "num_features",
    "missing_ratio",
    "runtime",
    "remaining_budget",
    "model_name",
    "complexity_hint",
    "action_type",
    "action_params",
    "predicted_gain",
    "observed_gain",       # backfilled by backfill_last_gain()
    "normalized_gain",     # observed_gain / (1 - best_score_at_decision), cross-dataset comparable
    "status",              # "pending", "completed", "failed", "incomplete"
]


def _append(path: Path, row: dict, write_header: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def record(
    state: StateObject,
    action: CandidateAction,
    predicted_gain: float = 0.0,
    run_id: str | None = None,
    dataset_id: str | None = None,
    dataset_fingerprint: str | None = None,
    seed: int | None = None,
    condition: str | None = None,
    experience_mode: str | None = None,
    timestamp: str | None = None,
) -> None:
    """Append a row for the selected action. observed_gain left blank until backfilled."""
    from datetime import datetime, timezone

    eff_run_id = run_id or getattr(state.meta, "run_id", None) or "unknown_run"
    eff_dataset_id = (
        dataset_id
        or getattr(state.dataset, "dataset_id", None)
        or getattr(state.dataset, "dataset_name", None)
        or "unknown_dataset"
    )
    eff_dataset_fingerprint = (
        dataset_fingerprint
        or getattr(state.dataset, "dataset_fingerprint", None)
        or "unknown_fingerprint"
    )
    eff_seed = seed if seed is not None else getattr(state.meta, "seed", 42)
    eff_condition = condition or "full"
    eff_exp_mode = experience_mode or "cold"
    eff_time = timestamp or getattr(state.meta, "timestamp", None) or datetime.now(timezone.utc).isoformat()

    row = {
        "dataset_id": eff_dataset_id,
        "dataset_fingerprint": eff_dataset_fingerprint,
        "run_id": eff_run_id,
        "seed": eff_seed,
        "condition": eff_condition,
        "experience_mode": eff_exp_mode,
        "timestamp": eff_time,
        "experiment_id": state.meta.experiment_id,
        "iteration": state.meta.iteration,
        "primary_metric": state.objective.primary_metric,
        "best_score": state.trajectory.best_score,
        "improvement_rate": state.trajectory.improvement_rate,
        "slope": state.trajectory.slope,
        "volatility": state.trajectory.volatility,
        "steps_since_improvement": state.trajectory.steps_since_improvement,
        "trend": state.trajectory.trend,
        "underfitting": state.signals.underfitting,
        "overfitting": state.signals.overfitting,
        "well_fitted": state.signals.well_fitted,
        "converged": state.signals.converged,
        "stagnating": state.signals.stagnating,
        "num_samples": state.dataset.num_samples,
        "num_features": state.dataset.num_features,
        "missing_ratio": state.dataset.missing_ratio,
        "runtime": state.resources.runtime,
        "remaining_budget": state.resources.remaining_budget,
        "model_name": state.model.model_name or "none",
        "complexity_hint": state.model.complexity_hint or "none",
        "action_type": action.action_type,
        "action_params": str(action.parameters),
        "predicted_gain": predicted_gain,
        "observed_gain": "",
        "normalized_gain": "",
        "status": "pending",
    }

    _append(_DATASET_PATH, row, not _DATASET_PATH.exists())

    # Also write to unified path (skip if None or same as run-specific)
    if _UNIFIED_PATH is not None and _UNIFIED_PATH != _DATASET_PATH:
        _append(_UNIFIED_PATH, row, not _UNIFIED_PATH.exists())


def backfill_last_gain(
    gain: float,
    status: str = "completed",
    run_id: str | None = None,
    experiment_id: str | None = None,
    iteration: int | None = None,
    dataset_id: str | None = None,
    dataset_fingerprint: str | None = None,
) -> bool:
    """Update observed_gain and normalized_gain of the matching pending row in both CSVs.

    A completed observation must match its exact originating run_id, experiment_id,
    iteration, and dataset identity/fingerprint to prevent cross-run contamination.
    """
    updated_any = False
    targets = [_DATASET_PATH]
    if _UNIFIED_PATH is not None and _UNIFIED_PATH != _DATASET_PATH:
        targets.append(_UNIFIED_PATH)
    for path in targets:
        if not path.exists():
            continue
        try:
            import csv as _csv
            rows = list(_csv.DictReader(path.open(encoding="utf-8")))
            if not rows:
                continue

            # Find matching row with empty observed_gain
            for row in reversed(rows):
                if row.get("observed_gain", "").strip() != "":
                    continue

                # Verify exact originating provenance match
                if run_id is not None and row.get("run_id") != run_id:
                    continue
                if experiment_id is not None and row.get("experiment_id") != experiment_id:
                    continue
                if iteration is not None and str(row.get("iteration")) != str(iteration):
                    continue
                if dataset_id is not None and row.get("dataset_id") != dataset_id:
                    continue
                if dataset_fingerprint is not None and row.get("dataset_fingerprint") != dataset_fingerprint:
                    continue

                row["observed_gain"] = str(round(gain, 6))
                best = float(row.get("best_score") or 0.0)
                metric = row.get("primary_metric", "accuracy")
                if metric in ("rmse", "mse", "mae", "log_loss"):
                    headroom = max(abs(best), 1e-4)
                elif best <= 1.0:
                    headroom = max(1.0 - best, 1e-4)
                else:
                    headroom = max(abs(best), 1.0)
                row["normalized_gain"] = str(round(gain / headroom, 6)) if headroom > 1e-6 else str(round(gain, 6))
                row["status"] = status

                updated_any = True
                break

            with path.open("w", newline="", encoding="utf-8") as f:
                writer = _csv.DictWriter(f, fieldnames=_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("backfill_last_gain failed for %s: %s", path, exc)

    return updated_any
