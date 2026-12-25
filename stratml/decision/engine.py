"""
engine.py
---------
Decision Engine — public entry point for the orchestrator.
All outputs (artifacts, logs, report, model) go to outputs/<run_id>/
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import json
import random
import uuid

from stratml.execution.schemas import DataProfile, ExperimentResult
from stratml.core.schemas import ActionDecision, CandidateAction

from stratml.decision.state.state_builder import build_state_from_profile, build_state
from stratml.decision.state.state_history import ExperimentHistory
from stratml.decision.actions.action_generator import generate
from stratml.decision.learning.dataset_builder import record as record_dataset, backfill_last_gain
from stratml.decision.learning.value_model import predict
from stratml.decision.learning.calibration import calibrate
from stratml.decision.learning.uncertainty import estimate
from stratml.decision.agents import performance_agent, efficiency_agent, stability_agent, coordinator_agent
from stratml.decision.agents.coordinator_agent import rank
from stratml.decision.policy.action_selector import select
from stratml.decision.logging import decision_logger
from stratml.decision.validation import counterfactual
from stratml.decision.agents import evaluator_agent
from stratml.decision.learning import dataset_builder
from stratml.decision.learning import meta_memory as _meta_memory
from stratml.decision.state.meta_features import extract as _extract_meta
from stratml.decision.learning import value_model as _value_model
from stratml.decision.llm_control import set_llm_mode, is_llm_enabled
import os


class DecisionEngine:
    def __init__(
        self,
        primary_metric: Optional[str] = None,
        optimization_goal: str = "maximize",
        allowed_models: Optional[list[str]] = None,
        evaluation_budget: Optional[int] = None,
        max_iterations: Optional[int] = None,
        budget: Optional[int] = None,
        time_budget: Optional[float] = None,
        run_id: Optional[str] = None,
        dl_hyperparams: Optional[dict] = None,
        seed: int = 42,
        history_mode: str = "independent",
        experience_mode: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        transfer_corpus_dir: Optional[str | Path] = None,
        llm_mode: Optional[bool] = None,
        enable_meta_memory: bool = True,
        enable_value_model: bool = True,
        enable_evaluator_feedback: bool = True,
    ) -> None:
        self.primary_metric    = primary_metric
        self.optimization_goal = optimization_goal
        self._metric_explicit  = primary_metric is not None
        self.allowed_models    = allowed_models
        if evaluation_budget is not None:
            self._evaluation_budget = evaluation_budget
        elif budget is not None:
            self._evaluation_budget = budget
        elif max_iterations is not None:
            self._evaluation_budget = max_iterations
        else:
            self._evaluation_budget = 20
        self.actual_evaluations = 0
        self.actual_fits        = 0
        self.time_budget       = time_budget
        self.dl_hyperparams    = dl_hyperparams or {}
        self.seed              = seed
        self._rng              = random.Random(seed)

        # Experience mode resolution: cold | transfer | continual | independent
        if experience_mode:
            exp_clean = str(experience_mode).strip().lower()
            self.experience_mode = exp_clean
            self.history_mode = "cold" if exp_clean == "cold" else exp_clean
        elif history_mode:
            hm_clean = str(history_mode).strip().lower()
            self.history_mode = hm_clean
            self.experience_mode = hm_clean
        else:
            self.experience_mode = "cold"
            self.history_mode = "cold"
        self.parent_run_id = parent_run_id
        self.transfer_corpus_dir = Path(transfer_corpus_dir) if transfer_corpus_dir else None

        # Ablation controls
        self.enable_meta_memory = bool(enable_meta_memory)
        self.enable_value_model = bool(enable_value_model)
        self.enable_evaluator_feedback = bool(enable_evaluator_feedback)

        # Canonical condition string
        mm = self.enable_meta_memory
        vm = self.enable_value_model
        ef = self.enable_evaluator_feedback
        if mm and vm and ef:
            self.condition = "full"
        elif not mm and vm and ef:
            self.condition = "MetaMemory OFF"
        elif mm and not vm and ef:
            self.condition = "Value Model OFF"
        elif mm and vm and not ef:
            self.condition = "Evaluator Feedback OFF"
        else:
            parts = []
            if not mm: parts.append("MetaMemory OFF")
            if not vm: parts.append("Value Model OFF")
            if not ef: parts.append("Evaluator Feedback OFF")
            self.condition = ", ".join(parts) if parts else "full"

        if not run_id:
            now_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            salt = uuid.uuid4().hex[:6]
            self.run_id = f"run_{now_str}_{salt}"
        else:
            self.run_id = run_id

        self._history               = ExperimentHistory()
        self._profile               = None
        self._models_tried: list[str] = []
        self._repeated_configs: int   = 0
        self._last_action: Optional[str]   = None
        self._last_action_success: Optional[bool] = None
        self._last_execution_status: Optional[str] = None
        self._last_action_outcome: Optional[str] = None
        self._last_best_score: Optional[float]    = None  # for observed_gain backfill
        self._dataset_fingerprint: Optional[str]  = None
        self._last_signals = None
        self._last_decision = None

        # Actual best validation model provenance
        self._best_model: Optional[str] = None
        self._best_val_score: Optional[float] = None

        # Redirect all outputs under outputs/<run_id>/
        self._out_dir = Path("outputs") / self.run_id
        self._out_dir.mkdir(parents=True, exist_ok=True)

        decision_logger._LOG_DIR      = self._out_dir / "decision_logs"
        counterfactual._CF_LOG        = self._out_dir / "decision_logs" / "counterfactual_log.jsonl"
        dataset_builder._DATASET_PATH = self._out_dir / "decision_logs" / "decision_dataset.csv"

        # Experience mode routing
        if self.experience_mode == "cold":
            dataset_builder._UNIFIED_PATH = None
            _value_model._DATASET_PATH = self._out_dir / "decision_logs" / "decision_dataset.csv"
            _value_model._HISTORY_MODE = "cold"
        elif self.experience_mode == "transfer":
            dataset_builder._UNIFIED_PATH = None  # Read-only! Never append to transfer corpus!
            t_dir = self.transfer_corpus_dir or Path("runs/transfer_corpus")
            if not t_dir.exists() and Path("runs/decision_logs").exists():
                t_dir = Path("runs/decision_logs")
            _value_model._DATASET_PATH = t_dir / "decision_dataset.csv"
            _value_model._HISTORY_MODE = "transfer"
        elif self.experience_mode == "continual":
            if self.parent_run_id:
                p_dir = Path("outputs") / self.parent_run_id / "decision_logs"
                dataset_builder._UNIFIED_PATH = None
                _value_model._DATASET_PATH = p_dir / "decision_dataset.csv"
            else:
                c_dir = Path("runs/decision_logs")
                dataset_builder._UNIFIED_PATH = c_dir / "decision_dataset.csv"
                _value_model._DATASET_PATH = c_dir / "decision_dataset.csv"
            _value_model._HISTORY_MODE = "continual"
        else:
            dataset_builder._UNIFIED_PATH = Path("runs/decision_logs/decision_dataset.csv")
            _value_model._DATASET_PATH = Path("runs/decision_logs/decision_dataset.csv")
            _value_model._HISTORY_MODE = self.history_mode

        # Record resolved LLM configuration (P0-7 & P0-3)
        set_llm_mode(llm_mode)
        self.llm_mode = llm_mode
        llm_active = is_llm_enabled()
        self.llm_config = {
            "provider": "groq",
            "model": "llama-3.3-70b-versatile",
            "llm_mode_configured": llm_mode,
            "llm_mode_enabled": llm_active,
            "temperature": {
                "action_generator": 0.2,
                "specialist_agents": 0.0,
                "coordinator_agent": 0.0,
                "evaluator_agent": 0.0,
            },
            "structured_output_schema": {
                "action_generator": "_CandidateList",
                "coordinator": "_CoordinatorOutput",
                "agents": "_Scores",
                "evaluator": "_AuditOutput",
            },
            "prompt_version": "v1_paper_frozen",
            "fallback_behavior": "rule_based",
        }
        art_dir = self._out_dir / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        (art_dir / "llm_config.json").write_text(json.dumps(self.llm_config, indent=2), encoding="utf-8")

        # Capture warm-start start snapshot at experiment initialization (P1-28 & P1-30)
        self._start_snapshot_locked = False
        self._start_snapshot = None
        self.start_snapshot = self.capture_start_snapshot()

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

    def capture_start_snapshot(self, lock: bool = False) -> dict:
        """Capture immutable start snapshot of historical experience at experiment initialization."""
        if getattr(self, "_start_snapshot_locked", False) and getattr(self, "_start_snapshot", None) is not None:
            return self._start_snapshot

        import hashlib
        from datetime import datetime, timezone

        now_iso = datetime.now(timezone.utc).isoformat()

        def _compute_hash(p: Optional[Path]) -> Optional[str]:
            if p is None or not p.exists() or p.stat().st_size == 0:
                return None
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            return h.hexdigest()

        if self.experience_mode == "cold":
            corpus_path = None
            meta_memory_path = None
            experience_source = "none"
        elif self.experience_mode in ("independent", "none") or self.history_mode == "independent":
            corpus_path = self._out_dir / "decision_logs" / "decision_dataset.csv"
            meta_memory_path = self._out_dir / "decision_logs" / "meta_memory.jsonl"
            experience_source = "none"
        elif self.experience_mode == "transfer":
            t_dir = self.transfer_corpus_dir or Path("runs/transfer_corpus")
            if not t_dir.exists() and Path("runs/decision_logs").exists():
                t_dir = Path("runs/decision_logs")
            corpus_path = t_dir / "decision_dataset.csv"
            meta_memory_path = t_dir / "meta_memory.jsonl"
            experience_source = "frozen_transfer_corpus"
        elif self.experience_mode == "continual":
            if self.parent_run_id:
                p_dir = Path("outputs") / self.parent_run_id / "decision_logs"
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

        if self.enable_value_model:
            c_path_str = str(corpus_path) if corpus_path is not None else None
            c_hash = _compute_hash(corpus_path) if (corpus_path is not None and corpus_path.exists()) else None
        else:
            c_path_str = None
            c_hash = None

        if self.enable_meta_memory:
            m_path_str = str(meta_memory_path) if meta_memory_path is not None else None
            m_hash = _compute_hash(meta_memory_path) if (meta_memory_path is not None and meta_memory_path.exists()) else None
        else:
            m_path_str = None
            m_hash = None


        snapshot = {
            "history_mode": self.history_mode,
            "experience_mode": self.experience_mode,
            "experience_source": experience_source,
            "parent_run_id": self.parent_run_id,
            "value_model_enabled": self.enable_value_model,
            "meta_memory_enabled": self.enable_meta_memory,
            "evaluator_feedback_enabled": self.enable_evaluator_feedback,
            "condition": self.condition,
            "start_timestamp": now_iso,
            "decision_corpus": {
                "path": c_path_str,
                "start_snapshot_hash": c_hash,
                "snapshot_hash": c_hash,
                "snapshot_timestamp": now_iso,
                "initialization_marker": "captured_at_experiment_start",
            },
            "meta_memory": {
                "path": m_path_str,
                "start_snapshot_hash": m_hash,
                "snapshot_hash": m_hash,
                "snapshot_timestamp": now_iso,
                "initialization_marker": "captured_at_experiment_start",
            },
        }

        self._start_snapshot = snapshot
        self.start_snapshot = snapshot
        if lock:
            self._start_snapshot_locked = True
            try:
                snap_path = self._out_dir / "artifacts" / "warm_start_start_snapshot.json"
                snap_path.parent.mkdir(parents=True, exist_ok=True)
                snap_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            except Exception:
                pass
        return snapshot

    def receive_profile(self, profile: DataProfile) -> ActionDecision:
        # Lock start snapshot before any decision or learning recording can occur
        self.capture_start_snapshot(lock=True)
        self._profile = profile
        self._dataset_fingerprint = getattr(profile, "dataset_fingerprint", None)
        if not self._metric_explicit or self.primary_metric is None:
            from stratml.core.metrics import resolve_canonical_metric
            n_classes = len(profile.class_distribution) if profile.class_distribution else None
            canon_primary, canon_goal, _ = resolve_canonical_metric(profile.problem_type, n_classes)
            self.primary_metric = canon_primary
            self.optimization_goal = canon_goal

        meta = _extract_meta(profile)
        if self.enable_meta_memory:
            mem_file = None
            if self.parent_run_id:
                mem_file = Path("outputs") / self.parent_run_id / "decision_logs" / "meta_memory.jsonl"
            elif self.transfer_corpus_dir:
                mem_file = Path(self.transfer_corpus_dir) / "meta_memory.jsonl"
            try:
                similar_models = _meta_memory.retrieve_similar_actions(
                    meta,
                    history_mode=self.history_mode,
                    current_run_id=self.run_id,
                    current_dataset_id=profile.dataset_name,
                    current_dataset_fingerprint=self._dataset_fingerprint,
                    memory_file=mem_file,
                )
            except TypeError:
                try:
                    similar_models = _meta_memory.retrieve_similar_actions(
                        meta,
                        history_mode=self.history_mode,
                        current_run_id=self.run_id,
                        current_dataset_id=profile.dataset_name,
                        current_dataset_fingerprint=self._dataset_fingerprint,
                    )
                except TypeError:
                    similar_models = _meta_memory.retrieve_similar_actions(meta)
        else:
            similar_models = []
        allowed = self.allowed_models
        if similar_models and allowed:
            # Prioritise similar models by moving them to front
            reordered = [m for m in similar_models if m in allowed]
            rest = [m for m in allowed if m not in reordered]
            allowed = reordered + rest
            self.allowed_models = allowed
        state = build_state_from_profile(
            profile,
            run_id=self.run_id,
            primary_metric=self.primary_metric,
            optimization_goal=self.optimization_goal,
            allowed_models=allowed,
            max_iterations=self.max_iterations,
            time_budget=self.time_budget,
            evaluation_budget=self.evaluation_budget,
        )
        return self._decide(state)

    def receive_result(self, result: ExperimentResult) -> ActionDecision:
        # Backfill observed_gain for the previous decision row
        from stratml.core.metrics import compute_semantic_gain, is_better_score, resolve_canonical_metric
        if self.primary_metric is None and self._profile is not None:
            n_classes = len(self._profile.class_distribution) if self._profile.class_distribution else None
            self.primary_metric, self.optimization_goal, _ = resolve_canonical_metric(self._profile.problem_type, n_classes)

        metric_name = self.primary_metric or (
            "rmse" if self._profile and self._profile.problem_type == "regression" else "roc_auc"
        )
        current_score = getattr(result.metrics, metric_name, None)
        effective_goal = self.optimization_goal
        if current_score is None:
            if metric_name in ("r2", "rmse", "mae", "mse"):
                if getattr(result.metrics, "r2", None) is not None:
                    current_score = result.metrics.r2
                    effective_goal = "maximize"
                elif getattr(result.metrics, "rmse", None) is not None:
                    current_score = result.metrics.rmse
                    effective_goal = "minimize"
                else:
                    current_score = 0.0
            else:
                if getattr(result.metrics, "accuracy", None) is not None:
                    current_score = result.metrics.accuracy
                    effective_goal = "maximize"
                elif getattr(result.metrics, "f1_score", None) is not None:
                    current_score = result.metrics.f1_score
                    effective_goal = "maximize"
                else:
                    current_score = 0.0
        current_score = float(current_score)

        # Determine action success/failure and separate execution status from action outcome (P0-27 & P1-27)
        is_failed = getattr(result, "failed", False) or getattr(result, "status", "") == "failed"
        if is_failed:
            execution_status = "failed"
            action_outcome = "failure"
            action_success = False
            gain = compute_semantic_gain(current_score, self._last_best_score, effective_goal) if self._last_best_score is not None else 0.0
        elif self._last_best_score is not None:
            execution_status = "completed"
            gain = compute_semantic_gain(current_score, self._last_best_score, effective_goal)
            if gain > 1e-6:
                action_outcome = "improvement"
                action_success = True
            elif gain < -1e-6:
                action_outcome = "degradation"
                action_success = False
            else:
                action_outcome = "neutral"
                action_success = True
        else:
            execution_status = "completed"
            action_outcome = "neutral"
            gain = 0.0
            action_success = True

        self._last_action_success = action_success
        self._last_execution_status = execution_status
        self._last_action_outcome = action_outcome

        if self._last_action is not None and self._last_decision is not None:
            backfill_last_gain(
                gain,
                run_id=self.run_id,
                experiment_id=self._last_decision.experiment_id,
                iteration=self._last_decision.iteration,
                dataset_id=self._profile.dataset_name if self._profile else None,
                dataset_fingerprint=self._dataset_fingerprint,
            )

        if not is_failed:
            if self._best_val_score is None or is_better_score(current_score, self._best_val_score, effective_goal):
                self._best_val_score = current_score
                self._best_model = result.model_name
                self._last_best_score = current_score
            elif self._last_best_score is None:
                self._last_best_score = current_score


        if result.model_name not in self._models_tried:
            self._models_tried.append(result.model_name)
        else:
            self._repeated_configs += 1

        evals_this = getattr(result, "eval_count", 1)
        self.actual_evaluations += evals_this
        self.actual_fits += getattr(result, "fit_count", 1)

        remaining = max(0.0, float(self.evaluation_budget - self.actual_evaluations))
        state = build_state(
            result,
            history=self._history,
            profile=self._profile,
            primary_metric=metric_name,
            optimization_goal=self.optimization_goal,
            allowed_models=self.allowed_models,
            max_iterations=self.max_iterations,
            time_budget=self.time_budget,
            previous_action=self._last_action,
            previous_action_success=self._last_action_success,
            models_tried=self._models_tried,
            repeated_configs=self._repeated_configs,
            remaining_budget=remaining,
            previous_signals=self._last_signals,
            execution_status=self._last_execution_status,
            action_outcome=self._last_action_outcome,
            evaluation_budget=self.evaluation_budget,
            actual_evaluations=self.actual_evaluations,
            actual_fits=self.actual_fits,
        )
        if self._last_decision is not None:
            if self.enable_evaluator_feedback:
                eval_log = self._out_dir / "decision_logs" / "evaluation_log.jsonl"
                evaluator_agent._EVAL_LOG = eval_log
                eval_record = evaluator_agent.audit(self._last_decision, result, state)
                eval_summary = {
                    "decision_validity": getattr(eval_record, "decision_validity", None),
                    "quality_risk": getattr(eval_record, "quality_risk", None),
                    "counterfactual_impact": getattr(eval_record, "counterfactual_impact", None),
                    "action_verdict": getattr(eval_record, "action_verdict", None),
                    "rationale": getattr(eval_record, "rationale", None),
                } if eval_record else None
            else:
                eval_record = None
                eval_summary = None

            # Reconstructable trajectory (P0-25 & P1-25): Link execution result and evaluator result to previous decision record
            next_state_id = f"{result.experiment_id}_{result.iteration}"
            exec_summary = {
                "experiment_id": result.experiment_id,
                "iteration": result.iteration,
                "model_name": result.model_name,
                "metrics": result.metrics.model_dump(),
                "runtime": result.runtime,
                "action_success": self._last_action_success,
                "execution_status": self._last_execution_status,
                "action_outcome": self._last_action_outcome,
                "gain": gain,
            }

            decision_logger.update_outcome(
                experiment_id=self._last_decision.experiment_id,
                iteration=self._last_decision.iteration,
                execution_result=exec_summary,
                evaluator_result=eval_summary,
                next_state_id=next_state_id,
            )
        return self._decide(state)

    def _decide(self, state) -> ActionDecision:
        candidates: list[CandidateAction] = generate(state)

        # P0-21: Value Model ablation control
        if self.enable_value_model:
            predictions = predict(state, candidates, seed=self.seed)
            has_learned_model = False
            try:
                import pandas as pd
                if _value_model._DATASET_PATH.exists():
                    df = pd.read_csv(_value_model._DATASET_PATH)
                    has_learned_model = (df.get("observed_gain") is not None and df["observed_gain"].notna().sum() >= 50)
            except Exception:
                has_learned_model = False
        else:
            from stratml.decision.learning.value_model import ValuePrediction
            predictions = [
                ValuePrediction(
                    action_type=c.action_type,
                    parameters=c.parameters,
                    predicted_gain=0.05,
                    predicted_cost=0.5,
                )
                for c in candidates
            ]
            has_learned_model = False

        calibrated  = calibrate(predictions)
        estimates   = estimate(calibrated, state)

        perf_scores = performance_agent.score(state, estimates)
        eff_scores  = efficiency_agent.score(state, estimates)
        stab_scores = stability_agent.score(state, estimates)

        update_log = self._out_dir / "decision_logs" / "coordinator_weight_updates.jsonl"
        eval_log = self._out_dir / "decision_logs" / "evaluation_log.jsonl"
        log_paths = [eval_log] if (self.enable_evaluator_feedback and eval_log.exists()) else []

        ranked = coordinator_agent.rank(
            state,
            estimates,
            perf_scores,
            eff_scores,
            stab_scores,
            log_paths=log_paths,
            has_learned_model=(self.enable_value_model and has_learned_model),
            update_log_path=update_log,
            run_id=self.run_id,
            enable_evaluator_feedback=self.enable_evaluator_feedback,
        )

        decision = select(state, ranked, rng=self._rng)

        # Inject DL hyperparams when running in DL mode
        if self.dl_hyperparams and decision.action_type != "terminate":
            decision.parameters.update(self.dl_hyperparams)

        # Find predicted_gain for the selected action
        selected_pred = next((p for p in predictions if p.action_type == decision.action_type), None)
        predicted_gain = selected_pred.predicted_gain if selected_pred else 0.0

        record_dataset(
            state,
            CandidateAction(action_type=decision.action_type, parameters=decision.parameters),
            predicted_gain=predicted_gain,
            run_id=self.run_id,
            dataset_id=self._profile.dataset_name if self._profile else None,
            dataset_fingerprint=self._dataset_fingerprint,
            seed=self.seed,
            condition=self.condition,
            experience_mode=self.experience_mode,
        )

        # Coordinator weights used for this decision (P0-23)
        coordinator_weights = coordinator_agent.get_current_weights()
        coordinator_weights["iteration"] = state.meta.iteration
        coordinator_learning_state = coordinator_agent.get_learning_state()

        # Ranked candidates information for runner-up traceability (P0-26)
        ranked_candidates = [
            {
                "candidate": {
                    "action_type": r.action_type,
                    "parameters": r.parameters,
                },
                "predicted_gain": r.predicted_gain,
                "predicted_cost": r.predicted_cost,
                "confidence": r.confidence,
                "agent_scores": {
                    "performance": r.agent_scores.performance,
                    "efficiency": r.agent_scores.efficiency,
                    "stability": r.agent_scores.stability,
                },
                "final_score": r.final_score,
                "rank": i + 1,
                "selected": (r.action_type == decision.action_type and r.parameters == decision.parameters),
                "rationale": r.rationale,
            }
            for i, r in enumerate(ranked)
        ]

        decision_logger.log(
            state,
            candidates,
            decision,
            coordinator_weights=coordinator_weights,
            coordinator_learning_state=coordinator_learning_state,
            ranked_candidates=ranked_candidates,
        )

        runner_up = ranked[1] if len(ranked) > 1 else None
        counterfactual.record(decision, runner_up)

        self._last_action         = decision.action_type
        self._last_best_score     = self._best_val_score if self._best_val_score is not None else state.trajectory.best_score
        self._last_signals        = state.signals
        self._last_decision       = decision

        if decision.action_type == "terminate":
            # Backfill the terminate row immediately — no further result will arrive.
            backfill_last_gain(
                0.0,
                run_id=self.run_id,
                experiment_id=decision.experiment_id,
                iteration=decision.iteration,
                dataset_id=self._profile.dataset_name if self._profile else None,
                dataset_fingerprint=self._dataset_fingerprint,
            )
            if self.enable_meta_memory and self._profile is not None:
                meta = _extract_meta(self._profile)
                best_model = self._best_model or (state.search.models_tried[-1] if state.search.models_tried else "unknown")
                best_score_to_record = self._best_val_score if self._best_val_score is not None else state.trajectory.best_score
                mem_file = self._out_dir / "decision_logs" / "meta_memory.jsonl"
                try:
                    _meta_memory.record_run(
                        meta,
                        best_model,
                        best_score_to_record,
                        self.run_id,
                        dataset_id=self._profile.dataset_name,
                        dataset_fingerprint=self._dataset_fingerprint,
                        condition=self.condition,
                        experience_mode=self.experience_mode,
                        seed=self.seed,
                        memory_file=mem_file,
                    )
                except TypeError:
                    _meta_memory.record_run(
                        meta,
                        best_model,
                        best_score_to_record,
                        self.run_id,
                    )
        return decision
