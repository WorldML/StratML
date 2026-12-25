"""
stratml/baselines/autosklearn_runner.py
---------------------------------------
Host-side adapter and orchestrator for Auto-sklearn 0.15.0 baseline.
Coordinates dataset splitting, subprocess execution into isolated Python 3.9 environment,
result parsing, manifest generation, and CanonicalExperimentResult serialization.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from stratml.core.metrics import resolve_canonical_metric, resolve_task_type
from stratml.core.schemas import CanonicalExperimentResult, TrajectoryStep
from stratml.execution.data.loader import load_dataframe
from stratml.execution.data.validator import build_dataset
from stratml.execution.data.profiler import build_profile
from stratml.execution.preprocessing.splitter import split_dataset
from stratml.execution.schemas import SplitConfig


class AutoSklearnRunner:
    """
    Subprocess-based host adapter executing Auto-sklearn inside an isolated Python environment
    while strictly complying with Phase 5 budget semantics (B in {10, 20}) and test-set isolation.
    """

    def __init__(
        self,
        evaluation_budget: int = 10,
        seed: int = 42,
        run_id: Optional[str] = None,
        time_budget: Optional[float] = None,
        per_run_time_limit: Optional[float] = None,
        split_method: str = "stratified",
        test_size: float = 0.2,
        val_size: float = 0.2,
        python_path: Optional[str] = None,
        allow_simulated: bool = False,
        resolved_config: Optional[dict] = None,
        log: Optional[Callable[[str], None]] = None,
    ):
        self.evaluation_budget = evaluation_budget
        self.seed = seed
        self.run_id = run_id or f"ask_{uuid.uuid4().hex[:8]}"
        self.time_budget = int(time_budget) if time_budget else 1800
        self.per_run_time_limit = int(per_run_time_limit) if per_run_time_limit else 300
        self.split_method = split_method
        self.test_size = test_size
        self.val_size = val_size
        self.python_path = python_path
        self.allow_simulated = allow_simulated
        self.resolved_config = resolved_config or {}
        self.log = log or (lambda msg: None)

    def resolve_python_executable(self) -> str:
        """
        Locate Python 3.9 environment configured for Auto-sklearn.
        Checks:
        1. Explicit python_path passed to constructor
        2. Environment variable STRATML_AUTOSKLEARN_PYTHON
        3. Common local paths (.venv-autosklearn/bin/python, ~/.virtualenvs/autosklearn/bin/python)
        4. Fallback to sys.executable if allow_simulated is True
        """
        if self.python_path and Path(self.python_path).exists():
            return str(Path(self.python_path).resolve())

        env_py = os.environ.get("STRATML_AUTOSKLEARN_PYTHON")
        if env_py and Path(env_py).exists():
            return str(Path(env_py).resolve())

        try:
            home_dir = Path.home()
            home_candidates = [
                home_dir / ".virtualenvs" / "autosklearn" / "bin" / "python",
                home_dir / ".conda" / "envs" / "autosklearn" / "bin" / "python",
            ]
        except Exception:
            home_candidates = []

        candidates = [
            Path(".venv-autosklearn") / "bin" / "python",
            Path(".venv-autosklearn") / "Scripts" / "python.exe",
        ] + home_candidates
        for cand in candidates:
            if cand.exists():
                return str(cand.resolve())

        which_ask = shutil.which("autosklearn-python")
        if which_ask:
            return which_ask

        if self.allow_simulated or os.environ.get("STRATML_AUTOSKLEARN_MOCK") == "1":
            return sys.executable

        raise FileNotFoundError(
            "Real Auto-sklearn requires an isolated Python 3.9 environment with Auto-sklearn 0.15.0 installed.\n"
            "Run `bash scripts/setup_autosklearn_env.sh` or set STRATML_AUTOSKLEARN_PYTHON.\n"
            "Simulation is disabled by default for scientific validity. Pass allow_simulated=True or --simulate-autosklearn to explicitly opt in for testing."
        )

    def run(self, dataset_path: str | Path, target_column: str) -> CanonicalExperimentResult:
        """
        Execute full baseline run under frozen experimental protocol.
        """
        dataset_path = Path(dataset_path)
        self.log(f"  [AutoSklearn] Ingesting dataset: {dataset_path}")

        # 1. Load and Profile Data
        df, dataset_name = load_dataframe(str(dataset_path))
        dataset = build_dataset(df, dataset_name, target_column)
        profile = build_profile(dataset, random_seed=self.seed)

        n_classes = len(profile.class_distribution) if profile.class_distribution else None
        task_type = resolve_task_type(profile.problem_type, n_classes)
        primary_metric, optimization_goal, secondary_metrics = resolve_canonical_metric(
            profile.problem_type, n_classes
        )

        self.log(
            f"  [AutoSklearn] Profile: {profile.rows} rows, {profile.columns} cols | "
            f"Task: {task_type} | Metric: {primary_metric} ({optimization_goal})"
        )

        # 2. Strict Dataset Splitting (60% Train, 20% Val, 20% Test)
        split_cfg = SplitConfig(
            method=self.split_method if profile.problem_type == "classification" else "random",
            test_size=self.test_size,
            val_size=self.val_size,
            random_seed=self.seed,
        )
        splits = split_dataset(dataset, split_cfg, profile.problem_type)

        # Combine X_train and X_val into a single dataframe for Auto-sklearn's internal holdout
        # Compute exact validation fraction relative to train_val combined
        train_val_df = pd.concat([
            pd.concat([splits.X_train, splits.y_train], axis=1),
            pd.concat([splits.X_val, splits.y_val], axis=1),
        ], axis=0).reset_index(drop=True)

        test_df = pd.concat([splits.X_test, splits.y_test], axis=1).reset_index(drop=True)

        val_ratio_internal = len(splits.X_val) / float(len(train_val_df))

        # 3. Prepare Run Directory & Data Files
        run_dir = Path("outputs") / self.run_id
        input_dir = run_dir / "input_data"
        input_dir.mkdir(parents=True, exist_ok=True)

        train_val_csv = input_dir / f"{dataset_name}_train_val.csv"
        test_csv = input_dir / f"{dataset_name}_test.csv"
        output_json = run_dir / "worker_result.json"

        train_val_df.to_csv(train_val_csv, index=False)
        test_df.to_csv(test_csv, index=False)

        # 4. Resolve Worker Python Executable
        py_exec = self.resolve_python_executable()
        has_real_autosklearn = self._is_real_autosklearn_available(py_exec)

        if not has_real_autosklearn:
            if not (self.allow_simulated or os.environ.get("STRATML_AUTOSKLEARN_MOCK") == "1"):
                raise FileNotFoundError(
                    f"Real Auto-sklearn 0.15.0 is not available in '{py_exec}'.\n"
                    "Run `bash scripts/setup_autosklearn_env.sh` or set STRATML_AUTOSKLEARN_PYTHON.\n"
                    "Simulation is disabled by default for scientific validity. Pass allow_simulated=True or --simulate-autosklearn to explicitly opt in for testing."
                )
            is_simulated = True
        else:
            is_simulated = False

        worker_script = Path(__file__).resolve().parent / "autosklearn_worker.py"
        cmd = [
            py_exec,
            str(worker_script),
            "--train-val-csv", str(train_val_csv),
            "--test-csv", str(test_csv),
            "--target-column", target_column,
            "--problem-type", profile.problem_type,
            "--task-type", task_type,
            "--metric", primary_metric,
            "--optimization-goal", optimization_goal,
            "--budget", str(self.evaluation_budget),
            "--seed", str(self.seed),
            "--val-size", str(val_ratio_internal),
            "--time-left-for-this-task", str(self.time_budget),
            "--per-run-time-limit", str(self.per_run_time_limit),
            "--output-json", str(output_json),
            "--run-id", self.run_id,
        ]
        if is_simulated:
            cmd.append("--simulate")

        self.log(f"  [AutoSklearn] Invoking worker: {py_exec} (budget={self.evaluation_budget}, seed={self.seed})")

        # 5. Launch Worker Subprocess
        start_time = datetime.now(timezone.utc)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.time_budget + 120,
            )
            worker_stdout = proc.stdout
            worker_stderr = proc.stderr
            returncode = proc.returncode
        except subprocess.TimeoutExpired as te:
            worker_stdout = te.stdout or ""
            worker_stderr = (te.stderr or "") + "\n[ERROR] Worker timed out."
            returncode = 124
        except Exception as ex:
            worker_stdout = ""
            worker_stderr = f"[ERROR] Failed to launch worker: {ex}"
            returncode = 1

        end_time = datetime.now(timezone.utc)
        elapsed_seconds = (end_time - start_time).total_seconds()

        # Log worker stderr if present
        if worker_stderr and worker_stderr.strip():
            self.log(f"  [AutoSklearn] Worker stderr: {worker_stderr.strip()[:300]}")

        # 6. Parse Worker Output JSON
        worker_data: Dict[str, Any] = {}
        if output_json.exists():
            try:
                worker_data = json.loads(output_json.read_text(encoding="utf-8"))
            except Exception as e:
                self.log(f"  [AutoSklearn] Warning: Failed to parse worker_result.json: {e}")

        # Handle Crash or Failure
        if returncode != 0 or worker_data.get("status") != "completed":
            self.log(f"  [AutoSklearn] Worker failed or terminated with code {returncode}")
            return self._build_failed_result(
                dataset_name=dataset_name,
                task_type=task_type,
                primary_metric=primary_metric,
                profile=profile,
                returncode=returncode,
                error_msg=worker_data.get("error", worker_stderr),
                elapsed=elapsed_seconds,
            )

        # 7. Build Trajectory and Manifest
        raw_traj = worker_data.get("trajectory", [])
        trajectory: List[TrajectoryStep] = [
            TrajectoryStep(
                evaluation=t.get("evaluation", i + 1),
                iteration=t.get("iteration", i + 1),
                model_name=t.get("model_name", "pipeline"),
                hyperparameters=t.get("hyperparameters", {}),
                validation_metrics={"primary_score": t.get("primary_score")} if t.get("primary_score") is not None else {},
                primary_metric=primary_metric,
                primary_score=t.get("primary_score"),
                runtime=t.get("runtime", 0.0),
                status=t.get("status", "completed"),
                cumulative_evaluations=t.get("cumulative_evaluations", i + 1),
                cumulative_fits=t.get("cumulative_fits", i + 1),
                repeated_config=t.get("repeated_config", False),
                decision_source="autosklearn",
            )
            for i, t in enumerate(raw_traj)
        ]

        actual_evals = worker_data.get("actual_evaluations", len(trajectory))
        actual_fits = worker_data.get("actual_fits", sum(1 for t in trajectory if t.status == "completed"))
        best_val = worker_data.get("best_validation_score")
        best_test = worker_data.get("best_test_score")
        termination_reason = worker_data.get("termination_reason", "budget_exhausted")

        manifest = {
            "manifest_version": "1.0",
            "system": "autosklearn",
            "run_id": self.run_id,
            "dataset": {
                "name": dataset_name,
                "path": str(dataset_path),
                "rows": profile.rows,
                "columns": profile.columns,
                "target_column": target_column,
            },
            "dataset_fingerprint": getattr(profile, "dataset_fingerprint", None),
            "task": profile.problem_type,
            "task_type": task_type,
            "seed": self.seed,
            "evaluation_budget": self.evaluation_budget,
            "configured_budget": self.evaluation_budget,
            "actual_evaluations": actual_evals,
            "actual_fits": actual_fits,
            "decision_iterations": actual_evals,
            "termination_reason": termination_reason,
            "best_validation_score": best_val,
            "best_test_score": best_test,
            "runtime": round(elapsed_seconds, 4),
            "budget": {
                "configured_budget": self.evaluation_budget,
                "evaluations_consumed": actual_evals,
                "model_fits": actual_fits,
                "budget_unit": "completed_candidate_model_evaluations",
            },
            "test_isolation": {
                "test_size": self.test_size,
                "train_val_size": len(train_val_df),
                "test_size_rows": len(test_df),
                "test_data_supplied_to_search": False,
                "final_evaluation_count": 1,
            },
            "metrics": {
                "primary_metric": primary_metric,
                "optimization_goal": optimization_goal,
                "test_metrics": worker_data.get("test_metrics", {}),
            },
            "results": {
                "primary_result_type": "native_ensemble",
                "ensemble_summary": worker_data.get("ensemble_summary", {}),
                "single_best_summary": worker_data.get("single_best_summary", {}),
            },
            "environment": worker_data.get("environment", {}),
            "resolved_experiment_config": self.resolved_config,
        }

        # Persist manifest and trajectory
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        traj_path = run_dir / "decision_logs" / "trajectory.json"
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        traj_path.write_text(json.dumps([t.model_dump() for t in trajectory], indent=2), encoding="utf-8")

        summary_path = run_dir / "evaluation_summary.json"
        summary_path.write_text(json.dumps({
            "run_id": self.run_id,
            "system": "autosklearn",
            "dataset": dataset_name,
            "seed": self.seed,
            "budget": self.evaluation_budget,
            "best_validation_score": best_val,
            "best_test_score": best_test,
            "primary_metric": primary_metric,
            "actual_evaluations": actual_evals,
            "actual_fits": actual_fits,
            "runtime": round(elapsed_seconds, 4),
            "test_metrics": worker_data.get("test_metrics", {}),
        }, indent=2), encoding="utf-8")

        self.log(
            f"  [AutoSklearn] Complete: {actual_evals}/{self.evaluation_budget} evaluations | "
            f"Best Val: {best_val} | Best Test: {best_test} | Runtime: {elapsed_seconds:.2f}s"
        )

        return CanonicalExperimentResult(
            system="autosklearn",
            dataset=dataset_name,
            task_type=task_type,
            seed=self.seed,
            evaluation_budget=self.evaluation_budget,
            actual_evaluations=actual_evals,
            actual_fits=actual_fits,
            decision_iterations=actual_evals,
            termination_reason=termination_reason,
            best_validation_score=best_val,
            best_test_score=best_test,
            runtime=round(elapsed_seconds, 4),
            trajectory=trajectory,
            manifest=manifest,
        )

    def _is_real_autosklearn_available(self, python_exec: str) -> bool:
        """Check if autosklearn can actually be imported by the given interpreter."""
        try:
            res = subprocess.run(
                [python_exec, "-c", "import autosklearn; print(autosklearn.__version__)"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return (res.returncode == 0)
        except Exception:
            return False

    def _build_failed_result(
        self,
        dataset_name: str,
        task_type: str,
        primary_metric: str,
        profile: Any,
        returncode: int,
        error_msg: str,
        elapsed: float,
    ) -> CanonicalExperimentResult:
        manifest = {
            "system": "autosklearn",
            "run_id": self.run_id,
            "status": "failed",
            "exit_code": returncode,
            "error": error_msg,
            "dataset": {"name": dataset_name},
            "seed": self.seed,
            "evaluation_budget": self.evaluation_budget,
            "actual_evaluations": 0,
            "actual_fits": 0,
            "runtime": round(elapsed, 4),
            "termination_reason": "failed",
        }
        manifest_path = Path("outputs") / self.run_id / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return CanonicalExperimentResult(
            system="autosklearn",
            dataset=dataset_name,
            task_type=task_type,
            seed=self.seed,
            evaluation_budget=self.evaluation_budget,
            actual_evaluations=0,
            actual_fits=0,
            decision_iterations=0,
            termination_reason="failed",
            best_validation_score=None,
            best_test_score=None,
            runtime=round(elapsed, 4),
            trajectory=[],
            manifest=manifest,
        )
