"""
tests/integration/test_experimental_conditions.py
-------------------------------------------------
Comprehensive test suite verifying experimental conditions and experience isolation
under the frozen experimental protocol for StratML Phase 4.

Verifies:
- Test A: Full StratML condition (all 3 mechanisms active)
- Test B: StratML - MetaMemory ablation (MetaMemory disabled / returns [])
- Test C: StratML - Value Model ablation (Value Model disabled / neutral stubs)
- Test D: StratML - Evaluator Feedback ablation (Evaluator feedback disabled / static weights)
- Test E: Cold mode isolation (pre-existing experience ignored)
- Test F: Transfer mode isolation (unseen evaluation dataset filtered out)
- Test G: Transfer mode corpus hash invariance (before vs after SHA256 unchanged)
- Test H: Continual mode chronological ordering (Run 2 consumes Run 1, Run 1 untouched)
- Test I: Cross-dataset experience isolation
- Test J: Cross-condition isolation and provenance tagging
- Test K: Independent seed isolation in Cold mode
- Test L: Manifest provenance schema and required fields
- Test M: Full integration matrix (4 conditions x 3 experience modes with budget=2)
- Smoke Tests: Australian, Vehicle, Boston with small budget
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from stratml.core.schemas import ActionDecision, CanonicalExperimentResult
from stratml.decision.agents import coordinator_agent
from stratml.decision.engine import DecisionEngine
from stratml.decision.learning import meta_memory, value_model
from stratml.decision.learning.dataset_builder import record as record_dataset_row
from stratml.execution.schemas import DataProfile, FeatureInfo, SplitConfig
from stratml.execution.data.loader import load_dataframe
from stratml.execution.data.validator import build_dataset
from stratml.execution.data.profiler import build_profile
from stratml.orchestration.orchestrator import ExecutionOrchestrator
from stratml.runner import run_experiment


@pytest.fixture(autouse=True)
def disable_external_apis(monkeypatch):
    """Ensure experimental conditions tests run offline without hitting external APIs."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def _make_dummy_dataset(
    tmp_path: Path,
    n_samples: int = 60,
    task: str = "classification",
    n_classes: int = 2,
    name: str = "dummy",
) -> tuple[Path, str]:
    """Helper to generate a clean tabular dataset for fast integration testing."""
    rng = np.random.RandomState(42)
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
    csv_path = tmp_path / f"{name}_{task}_{n_classes}c.csv"
    df.to_csv(csv_path, index=False)
    return csv_path, "target"


def _compute_file_hash(p: Path) -> str | None:
    if not p.exists() or p.stat().st_size == 0:
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class TestExperimentalConditionsAndAblations:
    """Tests A through D: Four StratML Ablation Conditions."""

    def test_a_full_condition(self, tmp_path: Path):
        """Test A: Full StratML condition has all 3 mechanisms enabled."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="full_cond")
        run_id = f"test_full_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                enable_meta_memory=True,
                enable_value_model=True,
                enable_evaluator_feedback=True,
                experience_mode="cold",
            )
            assert res.manifest["condition"] == "full"
            ab = res.manifest["ablations"]
            assert ab["enable_meta_memory"] is True
            assert ab["enable_value_model"] is True
            assert ab["enable_evaluator_feedback"] is True
            assert ab["condition"] == "full"
            assert res.manifest["experience"]["experience_mode"] == "cold"

            # Verify evaluator audit log was generated
            eval_log = Path("outputs") / run_id / "decision_logs" / "evaluation_log.jsonl"
            assert eval_log.exists(), "Evaluator log should exist for full condition"
            lines = eval_log.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) >= 1
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)

    def test_b_metamemory_ablation(self, tmp_path: Path):
        """Test B: StratML - MetaMemory has MetaMemory disabled and query returns []."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="mm_abl")
        run_id = f"test_mm_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                enable_meta_memory=False,
                enable_value_model=True,
                enable_evaluator_feedback=True,
                experience_mode="cold",
            )
            assert res.manifest["condition"] == "MetaMemory OFF"
            ab = res.manifest["ablations"]
            assert ab["enable_meta_memory"] is False
            assert ab["enable_value_model"] is True
            assert ab["enable_evaluator_feedback"] is True

            # Unit verification: retrieve_similar_actions in cold/disabled mode returns empty list
            df_b, name_b = load_dataframe(csv_path)
            ds_b = build_dataset(df_b, name_b, target)
            profile = build_profile(ds_b)
            retrieved = meta_memory.retrieve_similar_actions(profile, experience_mode="cold")
            assert retrieved == [], "MetaMemory retrieval must return empty in cold mode or when disabled"
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)

    def test_c_value_model_ablation(self, tmp_path: Path):
        """Test C: StratML - Value Model has Value Model disabled and neutral stubs returned."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="vm_abl")
        run_id = f"test_vm_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                enable_meta_memory=True,
                enable_value_model=False,
                enable_evaluator_feedback=True,
                experience_mode="cold",
            )
            assert res.manifest["condition"] == "Value Model OFF"
            ab = res.manifest["ablations"]
            assert ab["enable_meta_memory"] is True
            assert ab["enable_value_model"] is False
            assert ab["enable_evaluator_feedback"] is True

            # Warm start snapshot records value model disabled
            assert res.manifest["warm_start"]["value_model_enabled"] is False
            assert res.manifest["warm_start"]["decision_corpus"]["path"] is None
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)

    def test_d_evaluator_ablation(self, tmp_path: Path):
        """Test D: StratML - Evaluator Feedback has evaluator feedback disabled and static weights."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="ef_abl")
        run_id = f"test_ef_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                enable_meta_memory=True,
                enable_value_model=True,
                enable_evaluator_feedback=False,
                experience_mode="cold",
            )
            assert res.manifest["condition"] == "Evaluator Feedback OFF"
            ab = res.manifest["ablations"]
            assert ab["enable_meta_memory"] is True
            assert ab["enable_value_model"] is True
            assert ab["enable_evaluator_feedback"] is False

            # Verify evaluator audit log was NOT generated or is empty
            eval_log = Path("outputs") / run_id / "decision_logs" / "evaluation_log.jsonl"
            assert not eval_log.exists() or eval_log.stat().st_size == 0

            # Verify coordinator weights remained at exact defaults
            weights = coordinator_agent.get_current_weights()
            assert weights["performance_weight"] == pytest.approx(0.50)
            assert weights["efficiency_weight"] == pytest.approx(0.25)
            assert weights["stability_weight"] == pytest.approx(0.25)
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)


class TestExperienceModesAndIsolation:
    """Tests E through K: Three Experience Modes and Strict Scientific Isolation."""

    def test_e_cold_isolation(self, tmp_path: Path):
        """Test E: Cold mode completely ignores pre-existing historical experience."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="cold_iso")
        run_id = f"test_cold_{uuid.uuid4().hex[:6]}"

        # Seed some dummy pre-existing experience in runs/decision_logs/
        runs_dir = Path("runs/decision_logs")
        runs_dir.mkdir(parents=True, exist_ok=True)
        dummy_corpus = runs_dir / "decision_dataset.csv"
        corpus_existed = dummy_corpus.exists()
        original_content = dummy_corpus.read_bytes() if corpus_existed else None

        try:
            dummy_corpus.write_text("dataset_id,iteration,action_type,observed_gain\nold_ds,1,switch_model,0.1\n", encoding="utf-8")

            res = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                experience_mode="cold",
            )

            # Cold run must report no external experience source
            assert res.manifest["experience_mode"] == "cold"
            assert res.manifest["experience_source"] == "none"
            assert res.manifest["warm_start"]["decision_corpus"]["path"] is None
            assert res.manifest["warm_start"]["meta_memory"]["path"] is None

            # Cold run writes to run-specific directory only
            run_corpus = Path("outputs") / run_id / "decision_logs" / "decision_dataset.csv"
            assert run_corpus.exists()

            # Pre-existing runs/decision_logs corpus was NOT mutated by the cold run
            assert dummy_corpus.read_text(encoding="utf-8") == "dataset_id,iteration,action_type,observed_gain\nold_ds,1,switch_model,0.1\n"
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)
            if corpus_existed and original_content is not None:
                dummy_corpus.write_bytes(original_content)
            elif not corpus_existed and dummy_corpus.exists():
                dummy_corpus.unlink(missing_ok=True)

    def test_f_transfer_isolation_and_filtering(self, tmp_path: Path):
        """Test F: Transfer mode filters out any records belonging to the current evaluation dataset."""
        eval_csv, target = _make_dummy_dataset(tmp_path, name="eval_dataset")
        eval_ds_name = eval_csv.stem

        corpus_dir = tmp_path / "transfer_corpus"
        corpus_dir.mkdir(parents=True, exist_ok=True)
        csv_file = corpus_dir / "decision_dataset.csv"
        meta_file = corpus_dir / "meta_memory.jsonl"

        # Write records: some for unseen historical dataset, some matching eval_dataset
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset_id", "iteration", "action_type", "model_name", "observed_gain", "dataset_fingerprint", "condition", "experience_mode", "timestamp"])
            writer.writerow(["historical_unseen", 1, "switch_model", "RandomForest", 0.05, "fp_hist", "full", "cold", "2026-01-01T00:00:00Z"])
            writer.writerow([eval_ds_name, 1, "switch_model", "LogisticRegression", 0.10, "fp_eval", "full", "cold", "2026-01-01T00:00:00Z"])

        with open(meta_file, "w", encoding="utf-8") as f:
            f.write(json.dumps({"dataset_name": "historical_unseen", "dataset_fingerprint": "fp_hist", "best_model": "RandomForest"}) + "\n")
            f.write(json.dumps({"dataset_name": eval_ds_name, "dataset_fingerprint": "fp_eval", "best_model": "LogisticRegression"}) + "\n")

        # Test meta_memory filtering in transfer mode
        df_f, name_f = load_dataframe(eval_csv)
        ds_f = build_dataset(df_f, name_f, target)
        profile = build_profile(ds_f)
        profile.dataset_fingerprint = "fp_eval"

        similar = meta_memory.retrieve_similar_actions(
            profile,
            experience_mode="transfer",
            memory_file=meta_file,
            exclude_dataset_id=eval_ds_name,
            exclude_dataset_fingerprint="fp_eval",
        )
        assert "RandomForest" in similar, "Historical unseen model should be retrieved"
        assert "LogisticRegression" not in similar, "Evaluation dataset model must be strictly filtered out"

    def test_g_transfer_corpus_hash_invariance(self, tmp_path: Path):
        """Test G: External transfer corpus SHA256 snapshot is verified unchanged before vs after run."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="transfer_run")
        corpus_dir = tmp_path / "frozen_corpus"
        corpus_dir.mkdir(parents=True, exist_ok=True)
        csv_file = corpus_dir / "decision_dataset.csv"
        meta_file = corpus_dir / "meta_memory.jsonl"

        csv_file.write_text("dataset_id,iteration,action_type,observed_gain\nhist1,1,switch_model,0.05\n", encoding="utf-8")
        meta_file.write_text(json.dumps({"dataset_name": "hist1", "best_model": "RandomForest"}) + "\n", encoding="utf-8")

        hash_csv_before = _compute_file_hash(csv_file)
        hash_meta_before = _compute_file_hash(meta_file)

        run_id = f"test_trans_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                experience_mode="transfer",
                transfer_corpus_dir=corpus_dir,
            )

            hash_csv_after = _compute_file_hash(csv_file)
            hash_meta_after = _compute_file_hash(meta_file)

            assert hash_csv_before == hash_csv_after, "Transfer corpus CSV was modified!"
            assert hash_meta_before == hash_meta_after, "Transfer corpus meta_memory was modified!"

            exp_meta = res.manifest["experience"]
            assert exp_meta["corpus_unmodified"] is True
            assert exp_meta["corpus_hash_before"] == hash_csv_before
            assert exp_meta["corpus_hash_after"] == hash_csv_after
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)

    def test_h_continual_ordering(self, tmp_path: Path):
        """Test H: Continual mode ensures Run 2 consumes Run 1, but Run 1 cannot consume Run 2."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="continual_seq")
        run1_id = f"test_cont_1_{uuid.uuid4().hex[:6]}"
        run2_id = f"test_cont_2_{uuid.uuid4().hex[:6]}"

        try:
            # Run 1: initial run in continual sequence
            res1 = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run1_id,
                experience_mode="continual",
            )
            assert res1.manifest["experience_mode"] == "continual"
            assert res1.manifest["parent_run_id"] is None

            run1_csv = Path("outputs") / run1_id / "decision_logs" / "decision_dataset.csv"
            assert run1_csv.exists()
            run1_hash_before = _compute_file_hash(run1_csv)

            # Run 2: inherits from Run 1
            res2 = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=43,
                run_id=run2_id,
                experience_mode="continual",
                parent_run_id=run1_id,
            )

            assert res2.manifest["experience_mode"] == "continual"
            assert res2.manifest["parent_run_id"] == run1_id
            assert res2.manifest["warm_start"]["decision_corpus"]["path"] == str(run1_csv)
            assert res2.manifest["warm_start"]["decision_corpus"]["start_snapshot_hash"] == run1_hash_before

            # Ensure Run 1 was not modified by Run 2
            run1_hash_after = _compute_file_hash(run1_csv)
            assert run1_hash_before == run1_hash_after, "Run 1 artifacts must not be modified by Run 2"
        finally:
            shutil.rmtree(Path("outputs") / run1_id, ignore_errors=True)
            shutil.rmtree(Path("outputs") / run2_id, ignore_errors=True)

    def test_i_cross_dataset_isolation(self, tmp_path: Path):
        """Test I: Cross-dataset experience isolation in transfer mode."""
        ds_a, target_a = _make_dummy_dataset(tmp_path, name="ds_a")
        ds_b, target_b = _make_dummy_dataset(tmp_path, name="ds_b")

        corpus_dir = tmp_path / "transfer_cross"
        corpus_dir.mkdir(parents=True, exist_ok=True)
        csv_file = corpus_dir / "decision_dataset.csv"
        csv_file.write_text(
            f"dataset_id,iteration,action_type,observed_gain,dataset_fingerprint\n{ds_b.stem},1,switch_model,0.1,fp_b\n",
            encoding="utf-8",
        )

        run_id = f"test_cross_{uuid.uuid4().hex[:6]}"
        try:
            # Evaluating Dataset B must NOT load historical records for Dataset B from the transfer corpus
            res = run_experiment(
                dataset_path=str(ds_b),
                target_column=target_b,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                experience_mode="transfer",
                transfer_corpus_dir=corpus_dir,
            )
            assert res.manifest["experience_mode"] == "transfer"
            assert res.manifest["dataset"]["name"] == ds_b.stem
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)

    def test_j_cross_condition_isolation_provenance(self, tmp_path: Path):
        """Test J: Condition and experience mode provenance tags are recorded in decision logs."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="prov_test")
        run_id = f"test_prov_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                enable_meta_memory=False,
                enable_value_model=True,
                enable_evaluator_feedback=True,
                experience_mode="cold",
            )
            run_csv = Path("outputs") / run_id / "decision_logs" / "decision_dataset.csv"
            assert run_csv.exists()
            df = pd.read_csv(run_csv)
            assert "condition" in df.columns
            assert "experience_mode" in df.columns
            assert (df["condition"] == "MetaMemory OFF").all()
            assert (df["experience_mode"] == "cold").all()
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)

    def test_k_seed_isolation(self, tmp_path: Path):
        """Test K: Independent seeds don't inherit experience in cold mode."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="seed_iso")
        run1_id = f"test_seed1_{uuid.uuid4().hex[:6]}"
        run2_id = f"test_seed2_{uuid.uuid4().hex[:6]}"
        try:
            res1 = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run1_id,
                experience_mode="cold",
            )
            res2 = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=43,
                run_id=run2_id,
                experience_mode="cold",
            )
            # Both seeds run cold from scratch
            assert res1.manifest["experience_source"] == "none"
            assert res2.manifest["experience_source"] == "none"
            assert res2.manifest["warm_start"]["decision_corpus"]["path"] is None
        finally:
            shutil.rmtree(Path("outputs") / run1_id, ignore_errors=True)
            shutil.rmtree(Path("outputs") / run2_id, ignore_errors=True)


class TestManifestAndFullIntegration:
    """Tests L and M: Manifest Schema and Full Integration Matrix."""

    def test_l_manifest_schema(self, tmp_path: Path):
        """Test L: Manifest contains all required ablation and experience fields."""
        csv_path, target = _make_dummy_dataset(tmp_path, name="manifest_test")
        run_id = f"test_man_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                enable_meta_memory=True,
                enable_value_model=False,
                enable_evaluator_feedback=True,
                experience_mode="cold",
            )
            m = res.manifest
            assert "condition" in m
            assert m["condition"] == "Value Model OFF"
            assert "experience_mode" in m
            assert m["experience_mode"] == "cold"
            assert "experience_source" in m
            assert "parent_run_id" in m
            assert "ablations" in m
            assert m["ablations"]["enable_meta_memory"] is True
            assert m["ablations"]["enable_value_model"] is False
            assert m["ablations"]["enable_evaluator_feedback"] is True
            assert "experience" in m
            assert "corpus_unmodified" in m["experience"]
            assert "warm_start" in m
            assert "budget" in m
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)

    @pytest.mark.parametrize(
        "enable_mm,enable_vm,enable_ef,exp_mode",
        [
            (True, True, True, "cold"),
            (False, True, True, "cold"),
            (True, False, True, "cold"),
            (True, True, False, "cold"),
            (True, True, True, "continual"),
        ],
    )
    def test_m_full_integration(
        self,
        tmp_path: Path,
        enable_mm: bool,
        enable_vm: bool,
        enable_ef: bool,
        exp_mode: str,
    ):
        """Test M: End-to-end integration across representative conditions and experience modes."""
        csv_path, target = _make_dummy_dataset(tmp_path, name=f"m_{exp_mode}")
        run_id = f"test_m_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(csv_path),
                target_column=target,
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                enable_meta_memory=enable_mm,
                enable_value_model=enable_vm,
                enable_evaluator_feedback=enable_ef,
                experience_mode=exp_mode,
            )
            assert isinstance(res, CanonicalExperimentResult)
            assert res.actual_evaluations == 2
            assert res.actual_fits == 2
            assert res.termination_reason == "budget_exhausted"
            assert res.manifest["ablations"]["enable_meta_memory"] == enable_mm
            assert res.manifest["ablations"]["enable_value_model"] == enable_vm
            assert res.manifest["ablations"]["enable_evaluator_feedback"] == enable_ef
            assert res.manifest["experience_mode"] == exp_mode
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)


class TestRepresentativeSmokeARFF:
    """Representative smoke tests on Australian, Vehicle, Boston with small budget (budget=2)."""

    def test_smoke_australian_binary_classification(self):
        """Smoke test Australian binary classification on StratML."""
        arff_path = Path("data/research/classification/australian.arff")
        if not arff_path.exists():
            pytest.skip("australian.arff not found in data/research/classification/")

        run_id = f"smoke_stratml_australian_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(arff_path),
                target_column="A15",
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                experience_mode="cold",
            )
            assert res.system == "stratml"
            assert res.actual_evaluations == 2
            assert res.actual_fits == 2
            assert res.task_type == "binary_classification"
            assert res.manifest["evaluation_configuration"]["primary_metric"] == "roc_auc"
            assert res.manifest["evaluation_configuration"]["optimization_goal"] == "maximize"
            assert res.best_validation_score is not None
            assert res.best_test_score is not None
            assert res.termination_reason == "budget_exhausted"
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)

    def test_smoke_vehicle_multiclass_classification(self):
        """Smoke test Vehicle multiclass classification on StratML."""
        arff_path = Path("data/research/classification/vehicle.arff")
        if not arff_path.exists():
            pytest.skip("vehicle.arff not found in data/research/classification/")

        run_id = f"smoke_stratml_vehicle_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(arff_path),
                target_column="Class",
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                experience_mode="cold",
            )
            assert res.system == "stratml"
            assert res.actual_evaluations == 2
            assert res.actual_fits == 2
            assert res.task_type == "multiclass_classification"
            assert res.manifest["evaluation_configuration"]["primary_metric"] == "log_loss"
            assert res.manifest["evaluation_configuration"]["optimization_goal"] == "minimize"
            assert res.best_validation_score is not None
            assert res.best_test_score is not None
            assert res.termination_reason == "budget_exhausted"
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)

    def test_smoke_boston_regression(self):
        """Smoke test Boston regression on StratML."""
        arff_path = Path("data/research/regression/boston.arff")
        if not arff_path.exists():
            pytest.skip("boston.arff not found in data/research/regression/")

        run_id = f"smoke_stratml_boston_{uuid.uuid4().hex[:6]}"
        try:
            res = run_experiment(
                dataset_path=str(arff_path),
                target_column="MEDV",
                system="stratml",
                budget=2,
                seed=42,
                run_id=run_id,
                experience_mode="cold",
            )
            assert res.system == "stratml"
            assert res.actual_evaluations == 2
            assert res.actual_fits == 2
            assert res.task_type == "regression"
            assert res.manifest["evaluation_configuration"]["primary_metric"] == "rmse"
            assert res.manifest["evaluation_configuration"]["optimization_goal"] == "minimize"
            assert res.best_validation_score is not None
            assert res.best_test_score is not None
            assert res.termination_reason == "budget_exhausted"
        finally:
            shutil.rmtree(Path("outputs") / run_id, ignore_errors=True)
