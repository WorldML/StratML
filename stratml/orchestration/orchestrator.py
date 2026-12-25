"""
orchestrator.py
---------------
Phase 9 — Main execution loop. Wires all components together.
Budget enforcement lives here.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

from stratml.execution.data.loader import load_dataframe
from stratml.execution.data.validator import build_dataset
from stratml.execution.data.profiler import build_profile
from stratml.execution.preprocessing.splitter import split_dataset
from stratml.execution.preprocessing.preprocessor import apply_preprocessing
from stratml.execution.config.experiment_config_builder import build_experiment_config
from stratml.execution.metrics.metrics_engine import compute_metrics
from stratml.execution.artifacts.artifact_manager import save_artifacts
from stratml.execution.pipelines.ml_pipeline import run_ml_pipeline
from stratml.execution.result_builder import build_experiment_result
from stratml.execution.schemas import (
    ActionDecision, ExperimentResult, DataProfile,
    SplitConfig, ResourceUsage, CanonicalExperimentResult,
)


# Type alias for the two Team B interface callables
SendProfileFn = Callable[[DataProfile], ActionDecision]
SendResultFn  = Callable[[ExperimentResult], ActionDecision]


class ExecutionOrchestrator:
    """
    Drives the full experiment loop.

    Usage:
        orchestrator = ExecutionOrchestrator(
            send_profile=team_b.receive_profile,
            send_result=team_b.receive_result,
        )
        orchestrator.run("data/iris.csv", "species")
    """

    def __init__(
        self,
        send_profile: SendProfileFn,
        send_result: SendResultFn,
        split_config: SplitConfig | None = None,
        time_budget: float | None = None,
        run_id: str = "run",
        log: Optional[Callable[[str], None]] = None,
        enable_mlflow: bool = False,
        tune: bool = False,
        evaluation_budget: int | None = None,
        max_iterations: int | None = None,
        budget: int | None = None,
        resolved_config: Optional[dict] = None,
        system: str = "stratml",
        experience_mode: str = "cold",
        parent_run_id: Optional[str] = None,
        transfer_corpus_dir: Optional[str | Path] = None,
    ) -> None:
        self.send_profile  = send_profile
        self.send_result   = send_result
        self.split_config  = split_config or SplitConfig(method="stratified")
        self.time_budget   = time_budget
        self.run_id        = run_id
        self.log           = log or (lambda msg: None)
        self.enable_mlflow = enable_mlflow
        self.tune          = tune
        self.system        = system
        self.experience_mode = str(experience_mode).strip().lower()
        self.parent_run_id = parent_run_id
        self.transfer_corpus_dir = Path(transfer_corpus_dir) if transfer_corpus_dir else None
        # Canonical budget resolution: evaluation_budget > budget > max_iterations > default (20)
        if evaluation_budget is not None:
            self._evaluation_budget = int(evaluation_budget)
        elif budget is not None:
            self._evaluation_budget = int(budget)
        elif max_iterations is not None:
            self._evaluation_budget = int(max_iterations)
        else:
            self._evaluation_budget = 20
        self.resolved_config = resolved_config
        self.decision_iterations = 0
        self.actual_fits = 0
        self.actual_evaluations = 0
        self.total_runtime = 0.0
        self.decision_engine = getattr(self.send_profile, "__self__", None)
        self.termination_reason = "in_progress"
        self.budget_accounting: dict = {}
        self.manifest: dict | None = None
        self.trajectory: list = []
        self._seen_configs: set[str] = set()
        self.repeated_configs: int = 0
        self.best_val_score: Optional[float] = None
        self.best_test_score: Optional[float] = None
        self.result = None

    @property
    def evaluation_budget(self) -> int:
        return self._evaluation_budget

    @evaluation_budget.setter
    def evaluation_budget(self, val: int) -> None:
        self._evaluation_budget = val

    @property
    def max_iterations(self) -> int:
        return self._evaluation_budget

    @max_iterations.setter
    def max_iterations(self, val: int) -> None:
        self._evaluation_budget = val

    @property
    def configured_budget(self) -> int:
        return self._evaluation_budget

    def run(self, dataset_path: str, target_column: str) -> CanonicalExperimentResult:
        try:
            return self._run_internal(dataset_path, target_column)
        except Exception:
            if self.termination_reason == "in_progress":
                self.termination_reason = "execution_failure"
            raise

    def _run_internal(self, dataset_path: str, target_column: str) -> None:
        # ── Capture start snapshot before any profiling, training, or decision cycle can mutate experience (P1-28 & P1-30) ──
        engine = getattr(self.send_profile, "__self__", None)
        if engine is not None:
            if self.resolved_config and "ablations" in self.resolved_config:
                if "enable_meta_memory" in self.resolved_config["ablations"]:
                    engine.enable_meta_memory = self.resolved_config["ablations"]["enable_meta_memory"]
                if "enable_value_model" in self.resolved_config["ablations"]:
                    engine.enable_value_model = self.resolved_config["ablations"]["enable_value_model"]
                if "enable_evaluator_feedback" in self.resolved_config["ablations"]:
                    engine.enable_evaluator_feedback = self.resolved_config["ablations"]["enable_evaluator_feedback"]
            if self.resolved_config and "experience" in self.resolved_config:
                exp_c = self.resolved_config["experience"]
                if "mode" in exp_c:
                    engine.experience_mode = exp_c["mode"]
                    self.experience_mode = exp_c["mode"]
                if "parent_run_id" in exp_c:
                    engine.parent_run_id = exp_c["parent_run_id"]
                    self.parent_run_id = exp_c["parent_run_id"]
                if "transfer_corpus_dir" in exp_c:
                    engine.transfer_corpus_dir = Path(exp_c["transfer_corpus_dir"]) if exp_c["transfer_corpus_dir"] else None
                    self.transfer_corpus_dir = engine.transfer_corpus_dir

        import hashlib
        def _compute_hash(p: Optional[Path]) -> Optional[str]:
            if p is None or not p.exists() or p.stat().st_size == 0:
                return None
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            return h.hexdigest()

        # Capture transfer corpus hash before execution (Section 5)
        self.transfer_corpus_csv_before_hash = None
        self.transfer_corpus_meta_before_hash = None
        if self.experience_mode == "transfer":
            t_dir = self.transfer_corpus_dir or getattr(engine, "transfer_corpus_dir", None) or Path("runs/transfer_corpus")
            if not t_dir.exists() and Path("runs/decision_logs").exists():
                t_dir = Path("runs/decision_logs")
            self._transfer_corpus_dir_resolved = t_dir
            self.transfer_corpus_csv_before_hash = _compute_hash(t_dir / "decision_dataset.csv")
            self.transfer_corpus_meta_before_hash = _compute_hash(t_dir / "meta_memory.jsonl")

        if engine is not None and hasattr(engine, "capture_start_snapshot"):
            self.start_snapshot = engine.capture_start_snapshot(lock=True)
        else:
            self.start_snapshot = self._capture_start_snapshot(engine)

        try:
            start_snapshot_path = Path("outputs") / self.run_id / "artifacts" / "warm_start_start_snapshot.json"
            start_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            start_snapshot_path.write_text(json.dumps(self.start_snapshot, indent=2), encoding="utf-8")
        except Exception:
            pass

        # ── Phase 1+2: Ingest and profile ────────────────────────────────────
        self.log("  Loading dataset...")
        df, name = load_dataframe(dataset_path)
        dataset  = build_dataset(df, name, target_column)
        profile  = build_profile(dataset, random_seed=self.split_config.random_seed)
        self.log(f"  Profiled: {profile.rows} rows x {profile.columns} cols | {profile.problem_type}")

        # ── Phase 3: Split once, reuse across all iterations ─────────────────
        split_cfg = SplitConfig(
            method=self.split_config.method
            if profile.problem_type == "classification"
            else "random",
            test_size=self.split_config.test_size,
            val_size=self.split_config.val_size,
            random_seed=self.split_config.random_seed,
        )
        base_split = split_dataset(dataset, split_cfg, profile.problem_type)
        self.log(f"  Split: train={len(base_split.X_train)} | val={len(base_split.X_val)} | test={len(base_split.X_test)}")

        # ── Send DataProfile to Team B, receive first ActionDecision ─────────
        self.log("  Sending profile to Decision Engine...")
        action: ActionDecision = self.send_profile(profile)
        trigger_iter0 = (
            action.reason.trigger
            if hasattr(action.reason, "trigger")
            else (action.reason.get("trigger", str(action.reason)) if isinstance(action.reason, dict) else str(action.reason))
        )
        self.log(f"  Decision [iter 0]: action={action.action_type} | params={action.parameters} | trigger={trigger_iter0}")

        # Resolve canonical primary metric, optimization goal, and task type
        from stratml.core.metrics import resolve_canonical_metric, resolve_task_type, is_better_score
        n_classes = len(profile.class_distribution) if profile.class_distribution else None
        task_type = resolve_task_type(profile.problem_type, n_classes)
        engine_obj = getattr(self, "decision_engine", None) or getattr(self.send_profile, "__self__", None)
        canonical_primary, canonical_goal, _ = resolve_canonical_metric(
            profile.problem_type,
            n_classes,
            explicit_metric=getattr(engine_obj, "primary_metric", None),
            explicit_goal=getattr(engine_obj, "optimization_goal", None),
        )
        primary_metric = getattr(engine_obj, "primary_metric", None) or canonical_primary
        optimization_goal = getattr(engine_obj, "optimization_goal", None) or canonical_goal
        self.primary_metric = primary_metric
        self.optimization_goal = optimization_goal

        iteration     = 0
        total_runtime = 0.0
        current_model = action.parameters.get("model_name", "LogisticRegression")
        current_hyperparameters: dict = {}
        best_val_score: float = float("inf") if optimization_goal == "minimize" else float("-inf")
        best_config: Optional[ExperimentConfig] = None
        best_iteration: Optional[int] = None

        if action.action_type == "terminate":
            self.termination_reason = "agent_terminated"

        while action.action_type != "terminate":
            # ── Hard evaluation ceiling check before starting an evaluation ──
            if self.actual_evaluations >= self.evaluation_budget:
                self.termination_reason = "budget_exhausted"
                self.log(
                    f"  [Budget] Hard evaluation ceiling reached: {self.actual_evaluations} >= {self.evaluation_budget}. Terminating search."
                )
                break

            # ── Soft time budget check ───────────────────────────────────────
            if self.time_budget and total_runtime >= self.time_budget:
                self.termination_reason = "budget_exhausted"
                self.log(
                    f"  [Budget] Soft timeout reached: runtime {total_runtime:.2f}s >= budget {self.time_budget:.2f}s. Terminating search."
                )
                break

            remaining_budget = max(0, self.evaluation_budget - self.actual_evaluations)
            if remaining_budget <= 0:
                self.termination_reason = "budget_exhausted"
                break

            iteration += 1
            self.log(f"\n  --- Iteration {iteration} (Evaluations: {self.actual_evaluations}/{self.evaluation_budget}) ---")
            if "model_name" not in action.parameters:
                action.parameters["model_name"] = current_model
            # Carry forward previous hyperparameters for capacity/regularization actions
            if action.action_type in ("increase_model_capacity", "decrease_model_capacity", "modify_regularization", "change_optimizer"):
                for k, v in current_hyperparameters.items():
                    action.parameters.setdefault(k, v)
            current_model = action.parameters.get("model_name", current_model)
            self.log(f"  Training : {current_model} ({action.action_type}) ...")

            # ── Phase 4: Translate ActionDecision → ExperimentConfig ─────────
            config = build_experiment_config(
                action,
                tune=self.tune,
                seed=self.split_config.random_seed,
                max_evaluations=remaining_budget,
            )
            current_hyperparameters = dict(config.hyperparameters)

            # ── Phase 4b: Apply preprocessing ────────────────────────────────
            clean_split, applied_preprocessing = apply_preprocessing(
                base_split, config.preprocessing, profile, transform_test=False, seed=self.split_config.random_seed
            )

            # ── Phase 5: Train ────────────────────────────────────────────────
            t_start = time.perf_counter()
            dl_result = None
            pipeline_result = None
            eval_failed = False
            fail_exc = None
            try:
                if config.model_type == "ml":
                    pipeline_result = run_ml_pipeline(config, clean_split)
                else:
                    from stratml.execution.pipelines.dl_pipeline import run_dl_pipeline
                    tb_dir_train = str(Path("outputs") / self.run_id / "tensorboard" / config.experiment_id)
                    pipeline_result = run_dl_pipeline(config, clean_split, tensorboard_log_dir=tb_dir_train)
                    dl_result = pipeline_result
            except Exception as exc:
                eval_failed = True
                fail_exc = exc
                self.log(f"  [Failed Evaluation] Candidate model execution failed: {exc}")

            run_time = round(time.perf_counter() - t_start, 4)
            total_runtime += run_time
            self.total_runtime = total_runtime
            self.decision_iterations = iteration

            # Evaluation & Fit Accounting:
            # Rule: Attempted evaluations that fail STILL consume 1 model evaluation attempt from the budget.
            # This guarantees failures cannot cause infinite retries outside the budget.
            if eval_failed:
                fits_this_iter = 1
                evals_this_iter = 1
            else:
                fits_this_iter = getattr(pipeline_result, "fit_count", 1)
                evals_this_iter = getattr(pipeline_result, "eval_count", 1)

            self.actual_fits += fits_this_iter
            self.actual_evaluations += evals_this_iter

            dl_info = ""
            if dl_result is not None:
                dl_info = f" | device={dl_result.device_used} | epochs={dl_result.epochs_run} | early_stopped={dl_result.early_stopped}"
            self.log(f"  Trained in {run_time:.2f}s (evals={evals_this_iter}, fits={fits_this_iter}){dl_info}")

            # ── Phase 6: Metrics ──────────────────────────────────────────────
            if eval_failed:
                from stratml.execution.schemas import ExperimentMetrics, ArtifactRefs
                metrics = ExperimentMetrics(
                    accuracy=0.0 if profile.problem_type == "classification" else None,
                    roc_auc=0.0 if profile.problem_type == "classification" else None,
                    log_loss=999.0 if profile.problem_type == "classification" else None,
                    rmse=999999.0 if profile.problem_type == "regression" else None,
                    mae=999999.0 if profile.problem_type == "regression" else None,
                    r2=-999999.0 if profile.problem_type == "regression" else None,
                )
                primary = 999999.0 if optimization_goal == "minimize" else -999999.0
                is_best = False
                artifacts = ArtifactRefs(model_path="", metrics_file="", tensorboard_logs="")
            else:
                metrics = compute_metrics(
                    y_true=clean_split.y_val,
                    y_pred=pipeline_result.y_val_pred,
                    train_curve=pipeline_result.train_curve,
                    val_curve=pipeline_result.val_curve,
                    problem_type=profile.problem_type,
                    y_proba=getattr(pipeline_result, "y_val_proba", None),
                    classes=getattr(pipeline_result, "classes", None),
                    task_type=task_type,
                )

                primary = getattr(metrics, primary_metric, None)
                effective_goal = optimization_goal
                if primary is None:
                    if metrics.accuracy is not None:
                        primary = metrics.accuracy
                        effective_goal = "maximize"
                    elif metrics.r2 is not None:
                        primary = metrics.r2
                        effective_goal = "maximize"
                    else:
                        primary = 0.0

                if best_iteration is None:
                    is_best = True
                else:
                    is_best = is_better_score(primary, best_val_score, effective_goal)
                if is_best:
                    best_val_score = primary
                    best_config = config
                    best_iteration = iteration

                # ── Phase 7: Artifacts ────────────────────────────────────────────
                tb_dir = str(Path("outputs") / self.run_id / "tensorboard" / config.experiment_id) \
                    if config.model_type == "dl" else None

                # Save this iteration's artifacts in its dedicated subfolder
                iter_artifacts_root = Path("outputs") / self.run_id / "artifacts" / f"iter_{iteration}"
                artifacts = save_artifacts(
                    experiment_id=config.experiment_id,
                    model=pipeline_result.model,
                    metrics=metrics,
                    config=config,
                    tensorboard_log_dir=tb_dir,
                    artifacts_root=iter_artifacts_root,
                    dl_result=dl_result,
                    enable_mlflow=self.enable_mlflow,
                )

                # Preserve model artifact corresponding to the BEST validation score at the root
                if is_best:
                    save_artifacts(
                        experiment_id=config.experiment_id,
                        model=pipeline_result.model,
                        metrics=metrics,
                        config=config,
                        tensorboard_log_dir=tb_dir,
                        artifacts_root=Path("outputs") / self.run_id / "artifacts",
                        dl_result=dl_result,
                        enable_mlflow=False,
                    )

            # ── Phase 8: Assemble ExperimentResult ───────────────────────────
            gpu_used = dl_result is not None and dl_result.device_used != "cpu"
            result = build_experiment_result(
                config=config,
                metrics=metrics,
                train_curve=pipeline_result.train_curve if pipeline_result else [],
                validation_curve=pipeline_result.val_curve if pipeline_result else [],
                runtime=run_time,
                resource_usage=ResourceUsage(cpu_time_sec=run_time, gpu_used=gpu_used),
                artifacts=artifacts,
                preprocessing_applied=applied_preprocessing,
                iteration=iteration,
                dataset_name=profile.dataset_name,
                early_stopped=dl_result.early_stopped if dl_result else None,
                best_epoch=dl_result.best_epoch if dl_result else None,
                status="failed" if eval_failed else "completed",
                failed=eval_failed,
                eval_count=evals_this_iter,
                fit_count=fits_this_iter,
            )

            # Duplicate configuration accounting (Phase 2 & 3 compliance)
            config_sig = f"{config.model_name}:{json.dumps(config.hyperparameters, sort_keys=True)}"
            if config_sig in self._seen_configs:
                self.repeated_configs += 1
                is_duplicate = True
            else:
                self._seen_configs.add(config_sig)
                is_duplicate = False

            from stratml.core.schemas import TrajectoryStep
            traj_step = TrajectoryStep(
                evaluation=self.actual_evaluations,
                iteration=iteration,
                model_name=config.model_name,
                hyperparameters=dict(config.hyperparameters),
                validation_metrics=metrics.model_dump(exclude_none=True),
                primary_metric=primary_metric,
                primary_score=round(primary, 6) if primary is not None and primary not in (float("-inf"), float("inf")) else None,
                runtime=run_time,
                status="failed" if eval_failed else "completed",
                cumulative_evaluations=self.actual_evaluations,
                cumulative_fits=self.actual_fits,
                repeated_config=is_duplicate,
                decision_source=getattr(action.reason, "source", self.system) if hasattr(action, "reason") else self.system,
            )
            self.trajectory.append(traj_step)

            # ── Budget check (soft timeout) ───────────────────────────────────
            if self.time_budget and total_runtime >= self.time_budget:
                self.termination_reason = "budget_exhausted"
                self.log(
                    f"  [Budget] Soft timeout reached: runtime {total_runtime:.2f}s >= budget {self.time_budget:.2f}s. "
                    f"Completed iteration {iteration} cleanly without interrupting in-flight fit."
                )
                try:
                    self.send_result(result)
                except Exception:
                    pass
                break

            # ── Budget check (hard evaluation ceiling) ────────────────────────
            if self.actual_evaluations >= self.evaluation_budget:
                self.termination_reason = "budget_exhausted"
                self.log(
                    f"  [Budget] Hard evaluation ceiling reached: evaluations {self.actual_evaluations} >= budget {self.evaluation_budget}. "
                    f"Completed iteration {iteration} cleanly."
                )
                try:
                    self.send_result(result)
                except Exception:
                    pass
                break

            # ── Send result to Team B, receive next ActionDecision ────────────
            self.log(f"  Result   : primary={primary:.4f} | runtime={run_time:.2f}s")
            self.log("  Evaluating signals & deciding next action...")
            action = self.send_result(result)
            if action.action_type == "terminate":
                self.termination_reason = "agent_terminated"
                self.log(f"  Decision : terminate | trigger={getattr(action.reason, 'trigger', str(action.reason))}")
                break

            trigger_next = (
                action.reason.trigger
                if hasattr(action.reason, "trigger")
                else (action.reason.get("trigger", str(action.reason)) if isinstance(action.reason, dict) else str(action.reason))
            )
            self.log(f"  Decision : {action.action_type} | trigger={trigger_next} | confidence={action.confidence:.2f} | next={action.parameters}")

        # Final check for termination reason if not set
        if self.termination_reason == "in_progress":
            if self.actual_evaluations >= self.evaluation_budget or (self.time_budget and total_runtime >= self.time_budget):
                self.termination_reason = "budget_exhausted"
            else:
                self.termination_reason = "agent_terminated"

        # ── Test set evaluation ──────────────────────────────────────────────
        self.log(f"\n  --- Test Set Evaluation (Best Validation Score: {best_val_score:.4f} from Iteration {best_iteration}) ---")
        best_model_path = Path("outputs") / self.run_id / "artifacts" / "model.pkl"
        if best_config is not None and best_model_path.exists() and best_config.model_type == "ml":
            try:
                import joblib
                best_model = joblib.load(best_model_path)
                # Apply EXACT preprocessing from the best validation iteration to the test split
                test_split, _ = apply_preprocessing(
                    base_split, best_config.preprocessing, profile, transform_test=True, seed=self.split_config.random_seed
                )
                y_test_pred = best_model.predict(test_split.X_test)
                y_test_proba = None
                classes = getattr(best_model, "classes_", None)
                if hasattr(best_model, "predict_proba"):
                    try:
                        y_test_proba = best_model.predict_proba(test_split.X_test)
                    except Exception:
                        y_test_proba = None

                test_metrics = compute_metrics(
                    y_true=test_split.y_test,
                    y_pred=y_test_pred,
                    train_curve=[],
                    val_curve=[],
                    problem_type=profile.problem_type,
                    y_proba=y_test_proba,
                    classes=classes,
                    task_type=task_type,
                )
                primary_test = getattr(test_metrics, primary_metric, None)
                if primary_test is None:
                    primary_test = (
                        test_metrics.accuracy
                        if test_metrics.accuracy is not None
                        else (test_metrics.r2 if test_metrics.r2 is not None else 0.0)
                    )
                self.log(f"  Test metrics (best model {best_config.model_name}): primary={primary_test:.4f} ({primary_metric})")
                self.best_test_score = primary_test
                self.best_val_score = best_val_score if best_val_score not in (float("-inf"), float("inf")) else None
                # Persist test metrics alongside the model artifacts
                test_metrics_path = Path("outputs") / self.run_id / "artifacts" / "test_metrics.json"
                test_metrics_path.write_text(json.dumps(test_metrics.model_dump(), indent=2))
                self.log(f"  Test metrics saved to {test_metrics_path}")
            except Exception as exc:
                self.log(f"  Test set evaluation failed: {exc}")
        elif best_config is not None and best_config.model_type == "dl":
            pth_path = Path("outputs") / self.run_id / "artifacts" / "model.pth"
            if pth_path.exists():
                try:
                    import torch
                    from stratml.execution.pipelines.dl_architectures import build_model
                    ckpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
                    test_split, _ = apply_preprocessing(
                        base_split, best_config.preprocessing, profile, transform_test=True
                    )
                    X_test_np = test_split.X_test.values.astype(__import__("numpy").float32)
                    input_dim  = X_test_np.shape[1]
                    hp         = ckpt.get("hyperparameters", best_config.hyperparameters)
                    task       = hp.get("task", "classification")
                    classes    = sorted(base_split.y_train.unique()) if task != "regression" else []
                    output_dim = len(classes) if classes else 1
                    arch       = ckpt.get("architecture", hp.get("architecture", "MLP")).upper()
                    model      = build_model(arch, input_dim, output_dim, hp)
                    model.load_state_dict(ckpt["state_dict"])
                    model.eval()
                    import numpy as np
                    with torch.no_grad():
                        out = model(torch.tensor(X_test_np)).numpy()
                    y_test_proba = None
                    if task == "regression":
                        y_test_pred = out.squeeze(1)
                    else:
                        label_map = {i: c for i, c in enumerate(classes)}
                        y_test_pred = np.array([label_map[i] for i in out.argmax(axis=1)])
                        try:
                            import torch.nn.functional as F
                            y_test_proba = F.softmax(torch.tensor(out), dim=-1).numpy()
                        except Exception:
                            y_test_proba = None

                    test_metrics = compute_metrics(
                        y_true=test_split.y_test,
                        y_pred=y_test_pred,
                        train_curve=[],
                        val_curve=[],
                        problem_type=profile.problem_type,
                        y_proba=y_test_proba,
                        classes=classes,
                        task_type=task_type,
                    )
                    primary_test = getattr(test_metrics, primary_metric, None)
                    if primary_test is None:
                        primary_test = (
                            test_metrics.accuracy
                            if test_metrics.accuracy is not None
                            else (test_metrics.r2 if test_metrics.r2 is not None else 0.0)
                        )
                    self.log(f"  DL Test metrics: primary={primary_test:.4f} ({primary_metric})")
                    self.best_test_score = primary_test
                    self.best_val_score = best_val_score if best_val_score not in (float("-inf"), float("inf")) else None
                    test_metrics_path = Path("outputs") / self.run_id / "artifacts" / "test_metrics.json"
                    test_metrics_path.write_text(json.dumps(test_metrics.model_dump(), indent=2))
                    self.log(f"  Test metrics saved to {test_metrics_path}")
                except Exception as exc:
                    self.log(f"  DL test set evaluation failed: {exc}")
        else:
            self.log("  Skipped test set evaluation (no trained model).")


        # ── Computational Budget Accounting ──────────────────────────────────
        artifacts_dir = Path("outputs") / self.run_id / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        budget_accounting = {
            "run_id": self.run_id,
            "configured_budget": {
                "evaluation_budget": self.evaluation_budget,
                "configured_budget": self.evaluation_budget,
                "max_iterations": self.max_iterations,
                "timeout_per_run_seconds": self.time_budget,
                "tune": self.tune,
                "budget_type": "exploratory_tuned" if self.tune else "paper_standard",
                "timeout_semantics": "soft_boundary (in-progress iteration completes fully before timeout is enforced at iteration boundary)",
            },
            "actual_consumption": {
                "decision_iterations": self.decision_iterations,
                "model_evaluations": self.actual_evaluations,
                "actual_evaluations": self.actual_evaluations,
                "model_fits": self.actual_fits,
                "actual_fits": self.actual_fits,
                "repeated_configs": self.repeated_configs,
                "runtime_seconds": round(self.total_runtime, 4),
                "timeout_triggered": bool(self.time_budget and self.total_runtime >= self.time_budget),
            },
            "termination_reason": self.termination_reason,
            "paper_compliance": {
                "is_paper_standard": (not self.tune),
                "target_paper_config": {
                    "evaluation_budget": self.evaluation_budget,
                    "max_iterations": 5,
                    "tune": False,
                },
                "boundary_status": "COMPLIANT_PAPER_STANDARD" if not self.tune else "EXPLORATORY_TUNING_ACTIVE",
                "warning": (
                    f"Tuning (--tune) is enabled! This multiplies model fits per iteration ({self.actual_fits} fits vs {self.decision_iterations} iterations) "
                    "and departs from the target paper budget (tune=false)."
                    if self.tune else None
                ),
            },
        }
        self.budget_accounting = budget_accounting
        budget_path = artifacts_dir / "budget_accounting.json"
        budget_path.write_text(json.dumps(budget_accounting, indent=2))
        self.log(f"  Computational budget accounting saved to {budget_path}")

        # ── Canonical Experiment Manifest (P0-30) ─────────────────────────────
        from stratml.execution.pipelines.ml_pipeline import (
            PAPER_CLASSIFICATION_MODELS,
            PAPER_REGRESSION_MODELS,
        )
        from stratml.decision.actions.action_generator import PAPER_CLASSICAL_ACTIONS
        from stratml.execution.config.ml_mutations import get_paper_mutation_space
        from stratml.decision.llm_control import is_llm_enabled

        engine = getattr(self.send_profile, "__self__", None)

        llm_cfg = None
        llm_file = artifacts_dir / "llm_config.json"
        if llm_file.exists():
            try:
                llm_cfg = json.loads(llm_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        if llm_cfg is None and hasattr(engine, "llm_config"):
            llm_cfg = getattr(engine, "llm_config")
        if llm_cfg is None:
            llm_cfg = {
                "llm_mode_enabled": is_llm_enabled(),
                "fallback_behavior": "rule_based",
            }

        import subprocess
        import hashlib

        try:
            commit_hash = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).decode().strip()
        except Exception:
            commit_hash = "unknown"

        # Resolved ablations and condition (P1-21)
        enable_mm = getattr(engine, "enable_meta_memory", True)
        enable_vm = getattr(engine, "enable_value_model", True)
        enable_ef = getattr(engine, "enable_evaluator_feedback", True)
        if self.resolved_config and "ablations" in self.resolved_config:
            enable_mm = self.resolved_config["ablations"].get("enable_meta_memory", enable_mm)
            enable_vm = self.resolved_config["ablations"].get("enable_value_model", enable_vm)
            enable_ef = self.resolved_config["ablations"].get("enable_evaluator_feedback", enable_ef)

        if enable_mm and enable_vm and enable_ef:
            condition = "full"
        elif not enable_mm and enable_vm and enable_ef:
            condition = "MetaMemory OFF"
        elif enable_mm and not enable_vm and enable_ef:
            condition = "Value Model OFF"
        elif enable_mm and enable_vm and not enable_ef:
            condition = "Evaluator Feedback OFF"
        else:
            parts = []
            if not enable_mm: parts.append("MetaMemory OFF")
            if not enable_vm: parts.append("Value Model OFF")
            if not enable_ef: parts.append("Evaluator Feedback OFF")
            condition = ", ".join(parts) if parts else "full"

        # Check transfer corpus hash after run (Section 5)
        transfer_corpus_csv_after_hash = None
        transfer_corpus_meta_after_hash = None
        corpus_unmodified = True
        if self.experience_mode == "transfer":
            t_dir = self.transfer_corpus_dir or getattr(engine, "transfer_corpus_dir", None) or Path("runs/transfer_corpus")
            if not t_dir.exists() and Path("runs/decision_logs").exists():
                t_dir = Path("runs/decision_logs")
            transfer_corpus_csv_after_hash = _compute_hash(t_dir / "decision_dataset.csv")
            transfer_corpus_meta_after_hash = _compute_hash(t_dir / "meta_memory.jsonl")
            corpus_unmodified = (
                transfer_corpus_csv_after_hash == self.transfer_corpus_csv_before_hash
                and transfer_corpus_meta_after_hash == self.transfer_corpus_meta_before_hash
            )

        # Warm start start snapshot resolution (P1-28 & P1-30)
        history_mode = getattr(engine, "history_mode", "independent")
        experience_mode = getattr(engine, "experience_mode", self.experience_mode)
        if not hasattr(self, "start_snapshot") or self.start_snapshot is None:
            if engine is not None and hasattr(engine, "capture_start_snapshot"):
                self.start_snapshot = engine.capture_start_snapshot(lock=True)
            else:
                self.start_snapshot = self._capture_start_snapshot(engine)

        start_corpus = self.start_snapshot.get("decision_corpus", {})
        start_meta = self.start_snapshot.get("meta_memory", {})
        start_corpus_hash = start_corpus.get("start_snapshot_hash")
        start_meta_hash = start_meta.get("start_snapshot_hash")
        corpus_path_val = start_corpus.get("path")
        meta_path_val = start_meta.get("path")

        if not enable_vm or experience_mode == "cold":
            corpus_path_val = None
            start_corpus_hash = None
        elif corpus_path_val is None:
            corpus_path_val = str(Path("outputs") / self.run_id / "decision_logs" / "decision_dataset.csv" if history_mode == "independent" else Path("runs/decision_logs/decision_dataset.csv"))

        if not enable_mm or experience_mode == "cold":
            meta_path_val = None
            start_meta_hash = None
        elif meta_path_val is None:
            meta_path_val = str(Path("outputs") / self.run_id / "decision_logs" / "meta_memory.jsonl" if history_mode == "independent" else Path("runs/decision_logs/meta_memory.jsonl"))


        experience_source = self.start_snapshot.get("experience_source", "none")

        resolved_exp_config = {
            "seed": self.split_config.random_seed,
            "budget": {
                "evaluation_budget": self.evaluation_budget,
                "configured_budget": self.evaluation_budget,
                "max_iterations": self.max_iterations,
                "timeout_per_run_seconds": self.time_budget,
                "tune": self.tune,
            },
            "ablations": {
                "enable_meta_memory": enable_mm,
                "enable_value_model": enable_vm,
                "enable_evaluator_feedback": enable_ef,
                "condition": condition,
            },
            "experience": {
                "experience_mode": self.experience_mode,
                "parent_run_id": self.parent_run_id,
            },
            "llm_configuration": llm_cfg,
            "split_config": {
                "method": self.split_config.method,
                "test_size": self.split_config.test_size,
                "val_size": self.split_config.val_size,
                "random_seed": self.split_config.random_seed,
            },
        }
        if self.resolved_config:
            resolved_exp_config["mode"] = self.resolved_config.get("mode", "beginner")
            if "deep_learning" in self.resolved_config:
                resolved_exp_config["deep_learning"] = self.resolved_config["deep_learning"]

        config_hash = hashlib.sha256(json.dumps(resolved_exp_config, sort_keys=True).encode("utf-8")).hexdigest()

        warm_start_dict = {
            "history_mode": self.start_snapshot.get("history_mode", history_mode),
            "experience_mode": self.experience_mode,
            "experience_source": experience_source,
            "parent_run_id": self.parent_run_id,
            "value_model_enabled": self.start_snapshot.get("value_model_enabled", enable_vm),
            "meta_memory_enabled": self.start_snapshot.get("meta_memory_enabled", enable_mm),
            "evaluator_feedback_enabled": self.start_snapshot.get("evaluator_feedback_enabled", enable_ef),
            "condition": condition,
            "decision_corpus": {
                "path": corpus_path_val,
                "start_snapshot_hash": start_corpus_hash,
                "snapshot_hash": start_corpus_hash,
                "snapshot_timestamp": start_corpus.get("snapshot_timestamp"),
                "initialization_marker": "captured_at_experiment_start",
            },
            "meta_memory": {
                "path": meta_path_val,
                "start_snapshot_hash": start_meta_hash,
                "snapshot_hash": start_meta_hash,
                "snapshot_timestamp": start_meta.get("snapshot_timestamp"),
                "initialization_marker": "captured_at_experiment_start",
            },
        }

        manifest = {
            "manifest_version": "1.0",
            "system": self.system,
            "run_id": self.run_id,
            "dataset": {
                "name": profile.dataset_name,
                "path": str(dataset_path),
                "rows": profile.rows,
                "columns": profile.columns,
                "target_column": target_column,
            },
            "dataset_fingerprint": getattr(profile, "dataset_fingerprint", None),
            "task": profile.problem_type,
            "task_type": task_type,
            "seed": self.split_config.random_seed,
            "evaluation_budget": self.evaluation_budget,
            "configured_budget": self.evaluation_budget,
            "actual_evaluations": self.actual_evaluations,
            "actual_fits": self.actual_fits,
            "decision_iterations": self.decision_iterations,
            "termination_reason": self.termination_reason,
            "best_validation_score": self.best_val_score,
            "best_test_score": self.best_test_score,
            "runtime": round(self.total_runtime, 4),
            "budget": self.budget_accounting,
            "model_space": list(
                PAPER_REGRESSION_MODELS if profile.problem_type == "regression" else PAPER_CLASSIFICATION_MODELS
            ),
            "action_space": sorted(list(PAPER_CLASSICAL_ACTIONS)),
            "hyperparameter_mutation_space": get_paper_mutation_space(),
            "llm_configuration": llm_cfg,
            "resolved_experiment_config": resolved_exp_config,
            "config_hash": config_hash,
            "condition": condition,
            "experience_mode": self.experience_mode,
            "experience_source": experience_source,
            "parent_run_id": self.parent_run_id,
            "ablations": {
                "enable_meta_memory": enable_mm,
                "enable_value_model": enable_vm,
                "enable_evaluator_feedback": enable_ef,
                "condition": condition,
            },
            "experience": {
                "experience_mode": self.experience_mode,
                "experience_source": experience_source,
                "experience_corpus_hash": start_corpus_hash,
                "parent_run_id": self.parent_run_id,
                "corpus_hash_before": self.transfer_corpus_csv_before_hash,
                "corpus_hash_after": transfer_corpus_csv_after_hash,
                "meta_hash_before": self.transfer_corpus_meta_before_hash,
                "meta_hash_after": transfer_corpus_meta_after_hash,
                "corpus_unmodified": corpus_unmodified,
            },
            "start_snapshot_hash": start_corpus_hash,
            "warm_start": warm_start_dict,
            "warm_start_mode_corpus": {
                "history_mode": self.start_snapshot.get("history_mode", history_mode),
                "experience_mode": self.experience_mode,
                "experience_source": experience_source,
                "parent_run_id": self.parent_run_id,
                "corpus_path": corpus_path_val or (str(Path("outputs") / self.run_id / "decision_logs" / "decision_dataset.csv") if history_mode == "independent" else None),
                "corpus_snapshot_hash": start_corpus_hash,
                "start_snapshot_hash": start_corpus_hash,
                "meta_memory_path": meta_path_val or (str(Path("outputs") / self.run_id / "decision_logs" / "meta_memory.jsonl") if history_mode == "independent" else None),
                "meta_memory_snapshot_hash": start_meta_hash,
                "meta_memory_start_snapshot_hash": start_meta_hash,
                "enable_meta_memory": enable_mm,
                "enable_value_model": enable_vm,
                "enable_evaluator_feedback": enable_ef,
                "condition": condition,
                "dataset_fingerprint": getattr(profile, "dataset_fingerprint", None),
                "decision_corpus": warm_start_dict["decision_corpus"],
                "meta_memory": warm_start_dict["meta_memory"],
            },
            "stratml_version": {
                "version": "0.1.0",
                "commit": commit_hash,
            },
            "evaluation_configuration": {
                "split_method": self.split_config.method,
                "test_size": self.split_config.test_size,
                "val_size": self.split_config.val_size,
                "random_seed": self.split_config.random_seed,
                "primary_metric": primary_metric,
                "optimization_goal": optimization_goal,
                "best_val_score": best_val_score if best_val_score not in (float("-inf"), float("inf")) else None,
                "best_iteration": best_iteration,
                "best_model_name": getattr(best_config, "model_name", None),
            },

        }

        manifest_path = Path("outputs") / self.run_id / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.manifest = manifest
        self.log(f"  Experiment manifest saved to {manifest_path}")

        # Persist trajectory log
        traj_path = Path("outputs") / self.run_id / "decision_logs" / "trajectory.json"
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        traj_path.write_text(json.dumps([t.model_dump() for t in self.trajectory], indent=2), encoding="utf-8")

        from stratml.core.schemas import CanonicalExperimentResult
        canonical_result = CanonicalExperimentResult(
            system=self.system,
            dataset=profile.dataset_name,
            task_type=task_type,
            seed=self.split_config.random_seed,
            evaluation_budget=self.evaluation_budget,
            actual_evaluations=self.actual_evaluations,
            actual_fits=self.actual_fits,
            decision_iterations=self.decision_iterations,
            termination_reason=self.termination_reason,
            best_validation_score=self.best_val_score,
            best_test_score=self.best_test_score,
            runtime=round(self.total_runtime, 4),
            trajectory=self.trajectory,
            manifest=manifest,
        )
        self.result = canonical_result
        return canonical_result

    def _capture_start_snapshot(self, engine=None) -> dict:
        import hashlib
        from datetime import datetime, timezone

        history_mode = getattr(engine, "history_mode", "independent")
        experience_mode = getattr(engine, "experience_mode", self.experience_mode)
        parent_run_id = getattr(engine, "parent_run_id", self.parent_run_id)
        enable_vm = getattr(engine, "enable_value_model", True)
        enable_mm = getattr(engine, "enable_meta_memory", True)
        enable_ef = getattr(engine, "enable_evaluator_feedback", True)
        if self.resolved_config and "ablations" in self.resolved_config:
            enable_mm = self.resolved_config["ablations"].get("enable_meta_memory", enable_mm)
            enable_vm = self.resolved_config["ablations"].get("enable_value_model", enable_vm)
            enable_ef = self.resolved_config["ablations"].get("enable_evaluator_feedback", enable_ef)

        if experience_mode == "cold":
            corpus_path = None
            meta_memory_path = None
            experience_source = "none"
        elif experience_mode in ("independent", "none") or history_mode == "independent":
            out_dir = Path("outputs") / self.run_id
            corpus_path = out_dir / "decision_logs" / "decision_dataset.csv"
            meta_memory_path = out_dir / "decision_logs" / "meta_memory.jsonl"
            experience_source = "none"
        elif experience_mode == "transfer":
            t_dir = self.transfer_corpus_dir or getattr(engine, "transfer_corpus_dir", None) or Path("runs/transfer_corpus")
            if not t_dir.exists() and Path("runs/decision_logs").exists():
                t_dir = Path("runs/decision_logs")
            corpus_path = t_dir / "decision_dataset.csv"
            meta_memory_path = t_dir / "meta_memory.jsonl"
            experience_source = "frozen_transfer_corpus"
        elif experience_mode == "continual":
            if parent_run_id:
                p_dir = Path("outputs") / parent_run_id / "decision_logs"
                corpus_path = p_dir / "decision_dataset.csv"
                meta_memory_path = p_dir / "meta_memory.jsonl"
            else:
                c_dir = Path("runs/decision_logs")
                corpus_path = c_dir / "decision_dataset.csv"
                meta_memory_path = c_dir / "meta_memory.jsonl"
            experience_source = "continual"
        else:
            corpus_path = Path("runs/decision_logs/decision_dataset.csv")
            meta_memory_path = Path("runs/decision_logs/meta_memory.jsonl")
            experience_source = "shared"

        def _compute_hash(p: Optional[Path]) -> Optional[str]:
            if p is None or not p.exists() or p.stat().st_size == 0:
                return None
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            return h.hexdigest()

        c_path = str(corpus_path) if (enable_vm and corpus_path is not None) else None
        m_path = str(meta_memory_path) if (enable_mm and meta_memory_path is not None) else None
        c_hash = _compute_hash(corpus_path) if (enable_vm and corpus_path and corpus_path.exists()) else None
        m_hash = _compute_hash(meta_memory_path) if (enable_mm and meta_memory_path and meta_memory_path.exists()) else None

        if enable_mm and enable_vm and enable_ef:
            condition = "full"
        elif not enable_mm and enable_vm and enable_ef:
            condition = "MetaMemory OFF"
        elif enable_mm and not enable_vm and enable_ef:
            condition = "Value Model OFF"
        elif enable_mm and enable_vm and not enable_ef:
            condition = "Evaluator Feedback OFF"
        else:
            parts = []
            if not enable_mm: parts.append("MetaMemory OFF")
            if not enable_vm: parts.append("Value Model OFF")
            if not enable_ef: parts.append("Evaluator Feedback OFF")
            condition = ", ".join(parts) if parts else "full"

        now_iso = datetime.now(timezone.utc).isoformat()
        return {
            "history_mode": history_mode,
            "experience_mode": experience_mode,
            "experience_source": experience_source,
            "parent_run_id": parent_run_id,
            "value_model_enabled": enable_vm,
            "meta_memory_enabled": enable_mm,
            "evaluator_feedback_enabled": enable_ef,
            "condition": condition,
            "start_timestamp": now_iso,
            "decision_corpus": {
                "path": c_path,
                "start_snapshot_hash": c_hash,
                "snapshot_hash": c_hash,
                "snapshot_timestamp": now_iso,
                "initialization_marker": "captured_at_experiment_start",
            },
            "meta_memory": {
                "path": m_path,
                "start_snapshot_hash": m_hash,
                "snapshot_hash": m_hash,
                "snapshot_timestamp": now_iso,
                "initialization_marker": "captured_at_experiment_start",
            },
        }

