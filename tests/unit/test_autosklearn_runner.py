"""
tests/unit/test_autosklearn_runner.py
-------------------------------------
Unit and smoke test suite for the Auto-sklearn baseline integration (Phase 5).

Verifies:
- Blockers & Strict Opt-In Prevention (Negative Tests):
  - Test Block-1: Default runner does NOT allow simulation (allow_simulated=False by default)
  - Test Block-2: Critical Negative Test: Missing Auto-sklearn environment causes explicit failure, NOT silent simulation
  - Test Block-3: Critical Negative Test: run_experiment() fails explicitly without environment unless opt-in provided
  - Test Block-4: Explicit allow_simulated=True enables simulation
  - Test Block-5: Worker fails explicitly on missing autosklearn when --simulate is absent (no silent fallback)
  - Test Block-6: Worker executes simulation cleanly when --simulate is explicitly provided
- Protocol Semantics & Schemas (with explicit opt-in):
  - Test A: Environment detection & strict error handling
  - Test B: Worker invocation & argument construction
  - Test C: Result JSON schema validation
  - Test D: CanonicalExperimentResult conversion fidelity
  - Test E: Metric mapping & optimization directionality
  - Test F: Seed propagation & determinism
  - Test G: Budget B=10 enforcement & accounting
  - Test H: Budget B=20 enforcement & accounting
  - Test I: Early termination handling
  - Test J: Failure & timeout handling
  - Test K: Test-set isolation verification
  - Test L: Manifest generation & provenance completeness
  - Test M: Subprocess crash & error recovery
  - Test N: Ensemble vs Single-Best result extraction
  - Test Unified: run_experiment() with explicit simulation opt-in
  - Smoke 1: Australian binary classification (real env only; skips if unavailable)
  - Smoke 2: Vehicle multiclass classification (real env only; skips if unavailable)
  - Smoke 3: Boston regression (real env only; skips if unavailable)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

from stratml.baselines.autosklearn_runner import AutoSklearnRunner
from stratml.core.schemas import CanonicalExperimentResult, TrajectoryStep
from stratml.runner import run_experiment


def _make_dummy_dataset(
    tmp_path: Path,
    n_samples: int = 80,
    task: str = "classification",
    n_classes: int = 2,
    seed: int = 42,
) -> tuple[Path, str]:
    """Helper to generate a clean tabular dataset for testing."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, 4)
    if task == "classification":
        if n_classes == 2:
            y = rng.choice([0, 1], size=n_samples)
        else:
            y = rng.choice(list(range(n_classes)), size=n_samples)
    else:
        y = rng.randn(n_samples)

    df = pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"])
    df["target"] = y
    csv_path = tmp_path / f"dummy_{task}_{n_classes}c.csv"
    df.to_csv(csv_path, index=False)
    return csv_path, "target"


class TestAutoSklearnBlockerPrevention:
    """
    CRITICAL BLOCKER PREVENTION & SCIENTIFIC INTEGRITY TESTS:
    Proves that a normal 'autosklearn' invocation NEVER silently executes simulation.
    Simulation is strictly opt-in.
    """

    def test_block_1_default_runner_does_not_allow_simulation(self):
        """Test Block-1: Default AutoSklearnRunner MUST have allow_simulated=False."""
        runner = AutoSklearnRunner()
        assert runner.allow_simulated is False, (
            "allow_simulated must default to False to prevent silent simulation in production."
        )

    def test_block_2_critical_negative_test_missing_env_fails_without_simulation(self, tmp_path):
        """
        Test Block-2 (MANDATORY CRITICAL NEGATIVE TEST):
        Simulates the exact scientific risk scenario:
        - No Python 3.9 Auto-sklearn environment exists
        - Normal 'autosklearn' invocation (allow_simulated=False by default)
        - Auto-sklearn is unavailable in host
        Expected: Explicit FileNotFoundError, NOT a simulated result!
        """
        csv_path, target = _make_dummy_dataset(tmp_path)
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("STRATML_AUTOSKLEARN")}
        with patch.dict(os.environ, clean_env, clear=True):
            # Ensure no STRATML_AUTOSKLEARN_PYTHON or MOCK env vars exist
            runner = AutoSklearnRunner(
                python_path="/nonexistent/python3.9/bin/python",
                allow_simulated=False,  # default
            )
            with pytest.raises(FileNotFoundError) as exc_info:
                runner.run(csv_path, target)

            assert "Real Auto-sklearn requires an isolated Python 3.9 environment" in str(exc_info.value) or \
                   "Could not locate an isolated Python 3.9 environment" in str(exc_info.value) or \
                   "Real Auto-sklearn 0.15.0 is not available" in str(exc_info.value)

    def test_block_3_run_experiment_fails_without_explicit_simulation_opt_in(self, tmp_path):
        """
        Test Block-3: run_experiment(system='autosklearn') MUST fail explicitly
        when the real Auto-sklearn environment is missing, and NEVER silently simulate.
        """
        csv_path, target = _make_dummy_dataset(tmp_path)
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("STRATML_AUTOSKLEARN")}
        with patch.dict(os.environ, clean_env, clear=True):
            # When resolved_config has no simulation opt-in and python3.9 is missing:
            with patch.object(AutoSklearnRunner, "resolve_python_executable", side_effect=FileNotFoundError("Real Auto-sklearn not found")):
                with pytest.raises(FileNotFoundError) as exc_info:
                    run_experiment(
                        dataset_path=str(csv_path),
                        target_column=target,
                        system="autosklearn",
                        budget=5,
                        seed=42,
                    )
                assert "Real Auto-sklearn not found" in str(exc_info.value)

    def test_block_4_explicit_opt_in_enables_simulation(self, tmp_path):
        """Test Block-4: allow_simulated=True explicitly permits simulation for unit tests."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        runner = AutoSklearnRunner(allow_simulated=True, evaluation_budget=3, seed=42)
        res = runner.run(csv_path, target)
        assert isinstance(res, CanonicalExperimentResult)
        assert res.system == "autosklearn"
        assert res.actual_evaluations == 3

    def test_block_5_worker_fails_explicitly_on_missing_autosklearn_without_simulate_flag(self, tmp_path):
        """
        Test Block-5: Worker does NOT silently fall back to simulation after ImportError.
        If --simulate was NOT explicitly passed, it must fail explicitly with RuntimeError.
        """
        csv_path, target = _make_dummy_dataset(tmp_path)
        train_val_csv = tmp_path / "train_val.csv"
        test_csv = tmp_path / "test.csv"
        out_json = tmp_path / "out.json"

        df = pd.read_csv(csv_path)
        df.iloc[:60].to_csv(train_val_csv, index=False)
        df.iloc[60:].to_csv(test_csv, index=False)

        worker_script = Path(__file__).resolve().parents[2] / "stratml" / "baselines" / "autosklearn_worker.py"
        cmd = [
            sys.executable,
            str(worker_script),
            "--train-val-csv", str(train_val_csv),
            "--test-csv", str(test_csv),
            "--target-column", target,
            "--output-json", str(out_json),
            # Notice: NO --simulate argument!
        ]
        # In host environment where autosklearn is not installed:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode != 0, "Worker must exit with non-zero code when autosklearn is missing and --simulate is omitted"
        assert out_json.exists()
        out_data = json.loads(out_json.read_text())
        assert out_data["status"] == "failed"
        assert "Auto-sklearn is not installed in this environment" in out_data["error"]
        assert "pass --simulate" in out_data["error"]

    def test_block_6_worker_succeeds_when_simulate_flag_explicitly_passed(self, tmp_path):
        """Test Block-6: Worker executes simulation cleanly when --simulate is explicitly provided."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        train_val_csv = tmp_path / "train_val.csv"
        test_csv = tmp_path / "test.csv"
        out_json = tmp_path / "out.json"

        df = pd.read_csv(csv_path)
        df.iloc[:60].to_csv(train_val_csv, index=False)
        df.iloc[60:].to_csv(test_csv, index=False)

        worker_script = Path(__file__).resolve().parents[2] / "stratml" / "baselines" / "autosklearn_worker.py"
        cmd = [
            sys.executable,
            str(worker_script),
            "--train-val-csv", str(train_val_csv),
            "--test-csv", str(test_csv),
            "--target-column", target,
            "--output-json", str(out_json),
            "--simulate",  # Explicit opt-in!
            "--budget", "3",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0
        assert out_json.exists()
        out_data = json.loads(out_json.read_text())
        assert out_data["status"] == "completed"
        assert out_data["actual_evaluations"] == 3


class TestAutoSklearnEnvironmentAndInvocation:
    """Tests A through D: Environment detection, invocation, and schema."""

    def test_a_environment_detection(self, tmp_path):
        """Test A: Verifies detection via explicit path, env var, or fallback."""
        fake_py = tmp_path / "bin" / "python"
        fake_py.parent.mkdir(parents=True)
        fake_py.write_text("#!/bin/sh\n")

        # 1. Explicit path
        runner_explicit = AutoSklearnRunner(python_path=str(fake_py))
        assert runner_explicit.resolve_python_executable() == str(fake_py.resolve())

        # 2. Env var
        with patch.dict(os.environ, {"STRATML_AUTOSKLEARN_PYTHON": str(fake_py)}):
            runner_env = AutoSklearnRunner()
            assert runner_env.resolve_python_executable() == str(fake_py.resolve())

        # 3. Fallback only when allow_simulated=True
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("STRATML_AUTOSKLEARN")}
        with patch.dict(os.environ, clean_env, clear=True):
            runner_fallback = AutoSklearnRunner(allow_simulated=True)
            assert runner_fallback.resolve_python_executable() == sys.executable

        # 4. Strict error raised when allow_simulated=False and no env present
        with patch.dict(os.environ, clean_env, clear=True):
            runner_strict = AutoSklearnRunner(allow_simulated=False)
            with pytest.raises(FileNotFoundError):
                runner_strict.resolve_python_executable()

    def test_b_worker_invocation_and_arguments(self, tmp_path):
        """Test B: Verifies subprocess command arguments constructed properly."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        run_id = f"test_b_{uuid.uuid4().hex[:6]}"
        runner = AutoSklearnRunner(
            evaluation_budget=10,
            seed=42,
            run_id=run_id,
            allow_simulated=True,
        )

        with patch("subprocess.run") as mock_subproc:
            mock_subproc.return_value = MagicMock(returncode=0, stdout="", stderr="")
            # Mock writing worker output JSON
            out_json = Path("outputs") / run_id / "worker_result.json"
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps({
                "system": "autosklearn",
                "status": "completed",
                "actual_evaluations": 10,
                "actual_fits": 10,
                "decision_iterations": 10,
                "runtime": 1.5,
                "best_validation_score": 0.85,
                "best_test_score": 0.82,
                "trajectory": [],
                "termination_reason": "budget_exhausted",
            }))

            result = runner.run(csv_path, target)

            assert mock_subproc.called
            cmd = mock_subproc.call_args[0][0]
            assert "--budget" in cmd
            assert cmd[cmd.index("--budget") + 1] == "10"
            assert "--seed" in cmd
            assert cmd[cmd.index("--seed") + 1] == "42"
            assert "--metric" in cmd
            assert "--output-json" in cmd
            assert isinstance(result, CanonicalExperimentResult)

    def test_c_result_json_schema(self, tmp_path):
        """Test C: Directly verifies autosklearn_worker output JSON schema."""
        from stratml.baselines.autosklearn_worker import run_simulated_autosklearn

        csv_path, target = _make_dummy_dataset(tmp_path)
        train_val_csv = tmp_path / "train_val.csv"
        test_csv = tmp_path / "test.csv"

        df = pd.read_csv(csv_path)
        df.iloc[:60].to_csv(train_val_csv, index=False)
        df.iloc[60:].to_csv(test_csv, index=False)

        mock_args = MagicMock(
            train_val_csv=str(train_val_csv),
            test_csv=str(test_csv),
            target_column=target,
            problem_type="classification",
            task_type="binary_classification",
            metric="roc_auc",
            optimization_goal="maximize",
            budget=10,
            seed=42,
            val_size=0.25,
            ensemble_size=50,
        )
        res = run_simulated_autosklearn(mock_args)

        assert res["system"] == "autosklearn"
        assert res["status"] == "completed"
        assert res["evaluation_budget"] == 10
        assert res["actual_evaluations"] == 10
        assert "best_validation_score" in res
        assert "best_test_score" in res
        assert "trajectory" in res
        assert len(res["trajectory"]) == 10
        assert "ensemble_summary" in res
        assert "single_best_summary" in res

    def test_d_canonical_result_conversion_fidelity(self, tmp_path):
        """Test D: End-to-end execution maps cleanly to CanonicalExperimentResult."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        run_id = f"test_d_{uuid.uuid4().hex[:6]}"
        runner = AutoSklearnRunner(
            evaluation_budget=10,
            seed=42,
            run_id=run_id,
            allow_simulated=True,
        )
        res = runner.run(csv_path, target)

        assert isinstance(res, CanonicalExperimentResult)
        assert res.system == "autosklearn"
        assert res.evaluation_budget == 10
        assert res.actual_evaluations == 10
        assert res.actual_fits <= 10
        assert res.runtime > 0.0
        assert len(res.trajectory) == 10
        assert isinstance(res.trajectory[0], TrajectoryStep)
        assert res.manifest["system"] == "autosklearn"
        assert res.manifest["budget"]["configured_budget"] == 10


class TestAutoSklearnProtocolSemantics:
    """Tests E through K: Metrics, seeds, budget enforcement, test isolation."""

    def test_e_metric_mapping(self, tmp_path):
        """Test E: Verifies metric directionality across classification & regression."""
        # Binary Classification
        bin_csv, bin_target = _make_dummy_dataset(tmp_path, task="classification", n_classes=2)
        r_bin = AutoSklearnRunner(evaluation_budget=3, seed=42, allow_simulated=True)
        res_bin = r_bin.run(bin_csv, bin_target)
        assert res_bin.task_type == "binary_classification"
        assert res_bin.manifest["metrics"]["primary_metric"] == "roc_auc"
        assert res_bin.manifest["metrics"]["optimization_goal"] == "maximize"

        # Multiclass Classification
        mc_csv, mc_target = _make_dummy_dataset(tmp_path, task="classification", n_classes=3)
        r_mc = AutoSklearnRunner(evaluation_budget=3, seed=42, allow_simulated=True)
        res_mc = r_mc.run(mc_csv, mc_target)
        assert res_mc.task_type == "multiclass_classification"
        assert res_mc.manifest["metrics"]["primary_metric"] == "log_loss"
        assert res_mc.manifest["metrics"]["optimization_goal"] == "minimize"

        # Regression
        reg_csv, reg_target = _make_dummy_dataset(tmp_path, task="regression")
        r_reg = AutoSklearnRunner(evaluation_budget=3, seed=42, allow_simulated=True)
        res_reg = r_reg.run(reg_csv, reg_target)
        assert res_reg.task_type == "regression"
        assert res_reg.manifest["metrics"]["primary_metric"] == "rmse"
        assert res_reg.manifest["metrics"]["optimization_goal"] == "minimize"

    def test_f_seed_propagation(self, tmp_path):
        """Test F: Same seed produces identical trajectory; different seeds differ."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        r1 = AutoSklearnRunner(evaluation_budget=5, seed=42, allow_simulated=True)
        res1 = r1.run(csv_path, target)

        r2 = AutoSklearnRunner(evaluation_budget=5, seed=42, allow_simulated=True)
        res2 = r2.run(csv_path, target)

        r3 = AutoSklearnRunner(evaluation_budget=5, seed=999, allow_simulated=True)
        res3 = r3.run(csv_path, target)

        models1 = [t.model_name for t in res1.trajectory]
        models2 = [t.model_name for t in res2.trajectory]
        models3 = [t.model_name for t in res3.trajectory]

        assert models1 == models2, "Identical seeds must produce identical candidate sequence"
        assert models1 != models3, "Different seeds must produce different candidate sequence"

    def test_g_budget_10_enforcement(self, tmp_path):
        """Test G: When budget=10, exactly 10 candidate evaluations complete."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        runner = AutoSklearnRunner(evaluation_budget=10, seed=42, allow_simulated=True)
        res = runner.run(csv_path, target)

        assert res.actual_evaluations == 10
        assert len(res.trajectory) == 10
        assert res.evaluation_budget == 10
        assert res.termination_reason == "budget_exhausted"

    def test_h_budget_20_enforcement(self, tmp_path):
        """Test H: When budget=20, exactly 20 candidate evaluations complete."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        runner = AutoSklearnRunner(evaluation_budget=20, seed=42, allow_simulated=True)
        res = runner.run(csv_path, target)

        assert res.actual_evaluations == 20
        assert len(res.trajectory) == 20
        assert res.evaluation_budget == 20
        assert res.termination_reason == "budget_exhausted"

    def test_i_early_termination_and_timeout(self, tmp_path):
        """Test I: Worker gracefully handles timeout without crashing runner."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        runner = AutoSklearnRunner(
            evaluation_budget=20,
            seed=42,
            time_budget=0.001,  # Forces timeout
            allow_simulated=True,
        )
        res = runner.run(csv_path, target)
        assert res.system == "autosklearn"
        assert res.termination_reason in ("budget_exhausted", "failed", "timeout")

    def test_j_failure_handling(self, tmp_path):
        """Test J: Subprocess failure or corrupt output produces structured failure result."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        runner = AutoSklearnRunner(evaluation_budget=10, seed=42, allow_simulated=True)

        with patch("subprocess.run") as mock_subproc:
            mock_subproc.return_value = MagicMock(returncode=1, stdout="", stderr="Simulated fatal error")
            res = runner.run(csv_path, target)

            assert res.system == "autosklearn"
            assert res.termination_reason == "failed"
            assert res.actual_evaluations == 0
            assert res.best_test_score is None
            assert res.manifest["status"] == "failed"

    def test_k_test_set_isolation(self, tmp_path):
        """Test K: Verifies test set is never passed to search, evaluated strictly once."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        runner = AutoSklearnRunner(evaluation_budget=5, seed=42, allow_simulated=True)
        res = runner.run(csv_path, target)

        iso = res.manifest.get("test_isolation", {})
        assert iso.get("test_data_supplied_to_search") is False
        assert iso.get("final_evaluation_count") == 1
        assert res.best_test_score is not None

    def test_l_manifest_schema(self, tmp_path):
        """Test L: Manifest contains all mandatory protocol fields."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        runner = AutoSklearnRunner(evaluation_budget=5, seed=42, allow_simulated=True)
        res = runner.run(csv_path, target)

        m = res.manifest
        required_keys = [
            "manifest_version", "system", "run_id", "dataset", "task_type",
            "seed", "evaluation_budget", "actual_evaluations", "actual_fits",
            "termination_reason", "best_validation_score", "best_test_score",
            "runtime", "budget", "test_isolation", "metrics", "results", "environment",
        ]
        for key in required_keys:
            assert key in m, f"Manifest missing mandatory key: {key}"

    def test_n_ensemble_vs_single_best_extraction(self, tmp_path):
        """Test N: Both native ensemble and single best results are extracted."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        runner = AutoSklearnRunner(evaluation_budget=5, seed=42, allow_simulated=True)
        res = runner.run(csv_path, target)

        results = res.manifest.get("results", {})
        assert results.get("primary_result_type") == "native_ensemble"
        assert "ensemble_summary" in results
        assert "single_best_summary" in results
        assert results["single_best_summary"].get("single_best_test_score") is not None


class TestUnifiedRunnerIntegration:
    """Integration of Auto-sklearn with run_experiment()."""

    def test_run_experiment_autosklearn_with_simulation_opt_in(self, tmp_path):
        """Verify run_experiment(system='autosklearn') works when simulation is explicitly opted in."""
        csv_path, target = _make_dummy_dataset(tmp_path)
        res = run_experiment(
            dataset_path=str(csv_path),
            target_column=target,
            system="autosklearn",
            budget=5,
            seed=42,
            resolved_config={"simulate_autosklearn": True},
        )

        assert isinstance(res, CanonicalExperimentResult)
        assert res.system == "autosklearn"
        assert res.actual_evaluations == 5
        assert res.best_test_score is not None


class TestRepresentativeSmokeBenchmarks:
    """
    Engineering smoke tests on real OpenML datasets (budget=2).
    Requires a real isolated Auto-sklearn environment.
    If unavailable, skips cleanly rather than simulating.
    """

    @pytest.fixture(autouse=True)
    def check_real_env(self):
        runner = AutoSklearnRunner(allow_simulated=False)
        try:
            py = runner.resolve_python_executable()
            if not runner._is_real_autosklearn_available(py):
                pytest.skip("Real Auto-sklearn environment not available in resolved python; skipping smoke test without simulation")
        except FileNotFoundError:
            pytest.skip("Real Auto-sklearn environment not found; skipping smoke test without simulation")

    def test_smoke_australian_binary_classification(self):
        """Smoke test on Australian (binary classification)."""
        arff_path = Path("data/research/classification/australian.arff")
        if not arff_path.exists():
            pytest.skip("australian.arff benchmark not found")

        res = run_experiment(
            dataset_path=str(arff_path),
            target_column="A15",
            system="autosklearn",
            budget=2,
            seed=42,
        )
        assert res.system == "autosklearn"
        assert res.actual_evaluations == 2
        assert res.best_test_score is not None
        assert res.manifest["metrics"]["primary_metric"] == "roc_auc"

    def test_smoke_vehicle_multiclass_classification(self):
        """Smoke test on Vehicle (multiclass classification)."""
        arff_path = Path("data/research/classification/vehicle.arff")
        if not arff_path.exists():
            pytest.skip("vehicle.arff benchmark not found")

        res = run_experiment(
            dataset_path=str(arff_path),
            target_column="Class",
            system="autosklearn",
            budget=2,
            seed=42,
        )
        assert res.system == "autosklearn"
        assert res.actual_evaluations == 2
        assert res.best_test_score is not None
        assert res.manifest["metrics"]["primary_metric"] == "log_loss"

    def test_smoke_boston_regression(self):
        """Smoke test on Boston (regression)."""
        arff_path = Path("data/research/regression/boston.arff")
        if not arff_path.exists():
            pytest.skip("boston.arff benchmark not found")

        res = run_experiment(
            dataset_path=str(arff_path),
            target_column="MEDV",
            system="autosklearn",
            budget=2,
            seed=42,
        )
        assert res.system == "autosklearn"
        assert res.actual_evaluations == 2
        assert res.best_test_score is not None
        assert res.manifest["metrics"]["primary_metric"] == "rmse"
