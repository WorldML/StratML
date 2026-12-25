# Phase 4 Compatibility Audit: Experimental Conditions & Experience Isolation

**Evaluation Protocol:** *"Beyond Configuration Search: A State-Aware Framework for AutoML Experimentation"*  
**Audit Type:** Read-Only Source Code & Test Suite Compatibility Audit  
**Audit Date:** 2026-10-04  
**Auditor:** Antigravity Autonomous Agent (Google DeepMind)  
**Status:** Complete  

---

## 1. Scope

This audit performs an independent, read-only compatibility evaluation of the completed Phase 4 implementation against the frozen experimental protocol.

The audit explicitly covers:
- The 4 StratML ablation conditions (`Full StratML`, `StratML − MetaMemory`, `StratML − Value Model`, `StratML − Evaluator Feedback`).
- The 3 experience modes (`Cold`, `Transfer`, `Continual`).
- Strict scientific isolation across conditions, experience modes, datasets, and random seeds.
- Cryptographic verification of read-only transfer corpora (SHA256 before vs. after run).
- Chronological ordering and causality safeguards in continual sequences.
- Manifest provenance schema completeness.
- Quality, depth, and production validity of the test suite [`tests/integration/test_experimental_conditions.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/tests/integration/test_experimental_conditions.py).
- Representative benchmark smoke tests on Australian, Vehicle, and Boston datasets.

**Explicit Non-Scope:**
- Code modification (this audit is strictly read-only).
- Auto-sklearn baseline implementation (scheduled for a subsequent phase).
- Running the full 20-dataset experimental matrix.

---

## 2. Frozen Protocol Reference

The frozen experimental protocol defines the following non-negotiable boundaries:
- **Evaluation Datasets:** Exactly 20 benchmark datasets from OpenML (10 binary/multiclass classification, 10 regression).
- **Evaluation Budgets:** Maximum of **10** and **20** completed candidate model evaluations (separate accounting for evaluations, fits, and decision iterations).
- **Random Seeds:** Exactly **3 independent seeds** per experimental condition (e.g. 42, 43, 44).
- **Canonical Metrics:**
  - Binary classification: ROC-AUC (primary, maximize), F1 (secondary, maximize).
  - Multiclass classification: Log Loss (primary, minimize), F1 (secondary, maximize).
  - Regression: RMSE (primary, minimize), MAE (secondary, minimize), R² (secondary, maximize).
- **Ablation Conditions (4):**
  1. Full StratML (MetaMemory ON, Value Model ON, Evaluator Feedback ON)
  2. StratML − MetaMemory (MetaMemory OFF, Value Model ON, Evaluator Feedback ON)
  3. StratML − Value Model (MetaMemory ON, Value Model OFF, Evaluator Feedback ON)
  4. StratML − Evaluator Feedback (MetaMemory ON, Value Model ON, Evaluator Feedback OFF)
- **Experience Modes (3):**
  1. Cold (zero prior historical experience; intra-run experience permitted)
  2. Transfer (frozen read-only historical corpus from non-evaluation datasets; evaluation dataset strictly unseen)
  3. Continual (sequential runs on the same evaluation dataset; strict chronological ordering)
- **Scientific Boundaries:** Holdout test split isolated until post-search evaluation of the single best validation candidate; complete trajectory and manifest provenance.

---

## 3. Ablation Audit

Each of the four ablation conditions was traced through actual source code paths in [`stratml/decision/engine.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/engine.py), [`stratml/decision/agents/coordinator_agent.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/agents/coordinator_agent.py), [`stratml/decision/learning/value_model.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/value_model.py), and [`stratml/decision/learning/meta_memory.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/meta_memory.py).

### 3.1 Full StratML
- **MetaMemory ON:** [`meta_memory.retrieve_similar_actions()`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/meta_memory.py#L47) is invoked with dataset meta-features to reorder candidate models, and [`meta_memory.record_run()`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/meta_memory.py#L161) persists run reflections.
- **Value Model ON:** [`value_model.predict()`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/value_model.py) evaluates candidate actions; model fitting is active when $\ge 50$ rows accumulate.
- **Evaluator Feedback ON:** [`evaluator_agent.audit()`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/agents/evaluator_agent.py) executes upon receiving results, logs to `evaluation_log.jsonl`, and [`coordinator_agent.rank()`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/agents/coordinator_agent.py#L490) uses EMA to adapt agent weights.
- **Verdict:** **PASS**

### 3.2 StratML − MetaMemory
- **MetaMemory Inactive:** In `DecisionEngine.receive_profile()` (lines 349–361), when `self.enable_meta_memory is False`, `similar_models` is forced to `[]`, bypassing meta-memory retrieval. `self.allowed_models` is never reordered. In `capture_start_snapshot()`, `meta_memory.path` and hash are forced to `None`. In `_decide()`, `record_run()` is bypassed.
- **Value Model Active:** `self.enable_value_model` remains `True`, executing standard value prediction and training.
- **Evaluator Feedback Active:** `self.enable_evaluator_feedback` remains `True`, executing audits and weight adaptation.
- **Verdict:** **PASS**

### 3.3 StratML − Value Model
- **Value Model Inactive:** In `DecisionEngine._decide()` (lines 536–558), when `self.enable_value_model is False`, `predict()` is bypassed. The engine generates constant neutral stub predictions (`predicted_gain=0.05, predicted_cost=0.5`). `has_learned_model` is forced to `False`, bypassing value model weighting in coordinator ranking. `capture_start_snapshot()` forces `decision_corpus.path` and hash to `None`.
- **MetaMemory Active:** `self.enable_meta_memory` remains `True`; meta-features query past runs and prioritize model families.
- **Evaluator Feedback Active:** `self.enable_evaluator_feedback` remains `True`; audits and coordinator EMA proceed normally.
- **Verdict:** **PASS**

### 3.4 StratML − Evaluator Feedback
- **Evaluator Feedback Inactive:** In `DecisionEngine.receive_result()` (lines 494–508), when `self.enable_evaluator_feedback is False`, `evaluator_agent.audit()` is skipped entirely; `eval_record` and `eval_summary` are set to `None`, and `evaluation_log.jsonl` is not written. In `coordinator_agent._load_agent_weights()` (lines 134–142), weights are pinned strictly to defaults:
  $$w_{\text{perf}} = 0.50, \quad w_{\text{eff}} = 0.25, \quad w_{\text{stab}} = 0.25$$
  and learning state is deactivated (`weight_learning_enabled: False, weight_learning_active: False`).
- **MetaMemory Active:** `self.enable_meta_memory` remains `True`.
- **Value Model Active:** `self.enable_value_model` remains `True`.
- **Verdict:** **PASS**

---

## 4. Experience Mode Audit

### 4.1 Cold Mode
- **No Historical Ingestion:** In `DecisionEngine.capture_start_snapshot()` (lines 256–259), `corpus_path = None`, `meta_memory_path = None`, and `experience_source = "none"`. Start snapshot hashes are `None`.
- **No Cross-Run Leakage:** `dataset_builder._UNIFIED_PATH = None`. Cold run writes are confined exclusively to `outputs/<run_id>/decision_logs/decision_dataset.csv`. Pre-existing files in `runs/decision_logs/` are untouched.
- **Intra-Run Learning:** Decisions made during the current run are recorded in the run directory. If $\ge 50$ rows accumulate within the run, intra-run value model fitting is enabled.
- **Verdict:** **PASS**

### 4.2 Transfer Mode
- **Frozen Read-Only Corpus:** `dataset_builder._UNIFIED_PATH = None`. No writes occur to the transfer corpus directory.
- **Evaluation Dataset Exclusion:** Both dataset identity and fingerprint exclusion are strictly enforced in [`meta_memory.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/meta_memory.py#L107) and [`value_model.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/value_model.py#L125):
  $$\text{exclude if } \text{dataset\_id} = D_{\text{eval}} \lor \text{dataset\_fingerprint} = F_{\text{eval}}$$
- **Cryptographic Verification:** SHA256 hashes of `decision_dataset.csv` and `meta_memory.jsonl` are computed before execution in `orchestrator._run_internal()` (lines 166–175) and recomputed after execution (lines 724–737). The manifest records `corpus_hash_before`, `corpus_hash_after`, and `corpus_unmodified: true`.
- **Verdict:** **PASS**

### 4.3 Continual Mode
- **Sequential Consumption ($N \to N-1$):** When `parent_run_id` is supplied, `_value_model._DATASET_PATH` and `_meta_memory._MEMORY_FILE` point to `outputs/<parent_run_id>/decision_logs/`.
- **Parent Immutability:** The parent run directory is opened read-only. Run $N$ writes only to `outputs/<run_N_id>/`.
- **Strict Chronological Causality:** Run $N-1$ is executed and completed before Run $N$ begins. Backward reference is structurally impossible because Run $N-1$'s files were finalized prior to Run $N$'s instantiation.
- **Same-Dataset Constraint:** Provenance filtering in `meta_memory.py` (lines 98–106) and `value_model.py` (lines 120–124) restricts continual experience strictly to matching `dataset_id` / `dataset_fingerprint`.
- **Verdict:** **PASS**

---

## 5. Cross-Condition Isolation

- **Filesystem Isolation:** Every run is assigned an isolated directory `outputs/<run_id>/` keyed by UUID salt and timestamp.
- **Ablation Boundary:** In `DecisionEngine.__init__()`, ablation flags explicitly gate component execution paths. Disabling one mechanism does not leak state into or from another.
- **State Provenance Tagging:** Every observation recorded in `decision_dataset.csv` contains `condition` and `experience_mode` columns, providing verifiable attribution.
- **Module State Resetting:** Coordinator weights are reset via [`reset_weight_update_history()`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/agents/coordinator_agent.py#L84), and module-level dataset paths are rebound per `DecisionEngine` instance.
- **Verdict:** **PASS**

---

## 6. Cross-Seed Isolation

- **Seed Binding:** The random seed is propagated to data splitting (`train_test_split(..., random_state=seed)`), preprocessing (`SMOTE(random_state=seed)`), `RandomSearchSampler(seed=seed)`, and `DecisionEngine._rng = random.Random(seed)`.
- **Seed Independence in Cold Mode:** When Seed 1 completes, running Seed 2 creates an independent `run_id` with an isolated scratch directory. Seed 2 cannot inspect or load Seed 1's artifacts. Verified by `test_k_seed_isolation`.
- **Frozen Protocol Discrepancy Flag:**
  > [!IMPORTANT]
  > The frozen protocol specifies **3 independent seeds per condition** (`42, 43, 44`).  
  > The implementation report [`docs/EXPERIMENTAL_CONDITIONS_IMPLEMENTATION_REPORT.md`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/docs/EXPERIMENTAL_CONDITIONS_IMPLEMENTATION_REPORT.md) Section 18 mistakenly listed 5 seeds: `(42, 43, 44, 45, 46)`.  
  > **Audit Finding:** The code implementation accepts any integer seed passed to `run_experiment(..., seed=seed)` and is fully compatible with the protocol's 3 seeds. The discrepancy is strictly a documentation error in the Phase 4 implementation report.
- **Verdict:** **CONDITIONAL PASS** (Code is fully compliant; documentation erratum flagged).

---

## 7. Transfer Corpus Audit

- **Read-Only Invariant:** Verified. `dataset_builder._UNIFIED_PATH` is set to `None`, blocking the appending code path.
- **Anti-Leakage Exclusion:** Verified. Both dataset name and dataset fingerprint exclusions are enforced in [`meta_memory.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/meta_memory.py#L108-L112) and [`value_model.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/value_model.py#L125-L129).
- **Cryptographic Hash Verification:** Verified. SHA256 hashes are computed directly from raw byte streams before and after execution.
- **Production Corpus Status:** The production transfer corpus (200–300 historical observations across non-evaluation datasets) is not yet populated on disk. The test suite verified all transfer mechanisms using synthetic fixtures. Populating the physical corpus is an operational step required before running the full transfer experimental matrix.
- **Verdict:** **PASS** (Code architecture complete; production corpus generation pending).

---

## 8. Continual Ordering Audit

- **Trace of `parent_run_id`:**
  - `orchestrator.run()` passes `parent_run_id` to `DecisionEngine`.
  - In `engine.py`, `_value_model._DATASET_PATH` and `_meta_memory._MEMORY_FILE` are pointed directly to `outputs/<parent_run_id>/decision_logs/`.
  - In `orchestrator.py`, `start_snapshot["decision_corpus"]["path"]` records the parent CSV path, and its pre-run SHA256 hash is stored in `manifest["warm_start"]["decision_corpus"]["start_snapshot_hash"]`.
- **Run Chaining Architecture ($1 \to 2 \to 3$):**
  - Run 2 consuming Run 1 reads Run 1's decision dataset.
  - Run 2 writes only to `outputs/<run_2>/`.
  - Run 1's directory is never mutated (verified via before/after SHA256 check in `test_h_continual_ordering`).
  - *Architectural Note:* In a 3-step chain ($1 \to 2 \to 3$), setting `parent_run_id=run_2` causes Run 3 to consume Run 2's direct observations. If cumulative aggregation of all ancestral runs ($1 + 2$) is desired, child runs would need to concatenate parent logs or use the continual ledger mode (`runs/continual/`).
- **Verdict:** **PASS**

---

## 9. Manifest Audit

Every required provenance and reproducibility field was audited in [`stratml/orchestration/orchestrator.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/orchestration/orchestrator.py#L820-L875):

| Field | Source Location in `orchestrator.py` | Verified in Output? | Status |
| :--- | :--- | :--- | :--- |
| `condition` | Line 853: `"condition": condition` | Yes (`"full"`, `"MetaMemory OFF"`, etc.) | **PASS** |
| `experience_mode` | Line 854: `"experience_mode": self.experience_mode` | Yes (`"cold"`, `"transfer"`, `"continual"`) | **PASS** |
| `experience_source` | Line 855: `"experience_source": experience_source` | Yes (`"none"`, `"frozen_transfer_corpus"`, etc.)| **PASS** |
| `parent_run_id` | Line 856: `"parent_run_id": self.parent_run_id` | Yes (string or `null`) | **PASS** |
| `ablations` | Lines 857–862: full ablation flags dictionary | Yes (`enable_meta_memory`, etc.) | **PASS** |
| `experience` | Lines 863–872: experience metadata & hashes | Yes (`corpus_unmodified`, hashes) | **PASS** |
| `seed` | Line 834: `"seed": self.split_config.random_seed` | Yes (integer seed) | **PASS** |
| `dataset` | Lines 824–830: dataset name, path, rows, cols | Yes | **PASS** |
| `dataset_fingerprint` | Line 831: `"dataset_fingerprint"` | Yes (hash or `null`) | **PASS** |
| `evaluation_budget` | Line 835: `"evaluation_budget"` | Yes (10 or 20) | **PASS** |
| `actual_evaluations` | Line 837: `"actual_evaluations"` | Yes | **PASS** |
| `actual_fits` | Line 838: `"actual_fits"` | Yes | **PASS** |
| `decision_iterations` | Line 839: `"decision_iterations"` | Yes | **PASS** |
| `termination_reason` | Line 840: `"termination_reason"` | Yes (`"budget_exhausted"`, etc.) | **PASS** |
| `warm_start` | Line 874: `"warm_start"` dict with snapshot hashes | Yes | **PASS** |

All fields are constructed and emitted by the production orchestrator directly into `outputs/<run_id>/manifest.json`.

---

## 10. Test-Quality Audit

The 20 integration tests in [`tests/integration/test_experimental_conditions.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/tests/integration/test_experimental_conditions.py) were evaluated for empirical rigor:

| Test ID | Test Name | Tested Behavior | Synthetic vs Production | Quality Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Test A** | `test_a_full_condition` | All 3 mechanisms enabled; evaluator log created | Production pipeline | **PASS** |
| **Test B** | `test_b_metamemory_ablation` | MetaMemory returns `[]`; condition tag verified | Production + Component | **PASS** |
| **Test C** | `test_c_value_model_ablation` | Value model disabled; neutral stubs returned | Production pipeline | **PASS** |
| **Test D** | `test_d_evaluator_ablation` | Evaluator log omitted; weights locked at defaults | Production pipeline | **PASS** |
| **Test E** | `test_e_cold_isolation` | Cold mode ignores pre-existing corpus and writes isolated | Production pipeline | **PASS** |
| **Test F** | `test_f_transfer_isolation_and_filtering`| Evaluation dataset filtered out; historical retrieved | Component / Fixture | **PASS** |
| **Test G** | `test_g_transfer_corpus_hash_invariance` | SHA256 snapshot identical before vs after run | Production pipeline | **PASS** |
| **Test H** | `test_h_continual_ordering` | Run 2 consumes Run 1; Run 1 artifacts immutable | Production pipeline | **PASS** |
| **Test I** | `test_i_cross_dataset_isolation` | Cross-dataset leakage prevented in transfer mode | Production pipeline | **PASS** |
| **Test J** | `test_j_cross_condition_isolation_provenance`| Condition and experience mode tags in CSV logs | Production pipeline | **PASS** |
| **Test K** | `test_k_seed_isolation` | Independent seeds start from clean scratch state | Production pipeline | **PASS** |
| **Test L** | `test_l_manifest_schema` | Complete provenance schema validated in manifest | Production pipeline | **PASS** |
| **Test M** | `test_m_full_integration` | Parameterized matrix across 5 representative combinations | Production pipeline | **PASS** |
| **Smoke 1** | `test_smoke_australian_binary_classification`| OpenML Australian benchmark end-to-end execution | Production benchmark | **PASS** |
| **Smoke 2** | `test_smoke_vehicle_multiclass_classification`| OpenML Vehicle benchmark end-to-end execution | Production benchmark | **PASS** |
| **Smoke 3** | `test_smoke_boston_regression` | OpenML Boston benchmark end-to-end execution | Production benchmark | **PASS** |

The tests execute real training, real evaluation, and real manifest persistence. None rely on mock patching of core logic.

---

## 11. Smoke-Test Audit

The smoke tests executed during Phase 4 verification were audited:
- **Australian (`australian.arff`):**
  - Binary classification (690 rows, 14 features, target `A15`).
  - Evaluated under canonical primary metric: `roc_auc` (maximize).
  - Hard budget ceiling: $B=2$ evaluations.
  - Final test set evaluated strictly once on the best validation model.
  - Verification: **PASS**.
- **Vehicle (`vehicle.arff`):**
  - Multiclass classification (846 rows, 18 features, 4 classes, target `Class`).
  - Evaluated under canonical primary metric: `log_loss` (minimize).
  - Hard budget ceiling: $B=2$ evaluations.
  - Verification: **PASS**.
- **Boston (`boston.arff`):**
  - Regression (506 rows, 13 features, target `MEDV`).
  - Evaluated under canonical primary metric: `rmse` (minimize).
  - Hard budget ceiling: $B=2$ evaluations.
  - Verification: **PASS**.

*Interpretation Notice:* These smoke tests serve exclusively as **engineering validation** of the data ingestion, profiling, splitting, decision-making, budget enforcement, test isolation, and manifest generation pipeline. Their metric values are not scientific evidence for paper research questions.

---

## 12. Protocol Discrepancies

The following discrepancies between the implementation report and the frozen protocol were identified:

1. **Seed Count Discrepancy in Implementation Report:**
   - **Protocol Requirement:** Exactly **3 independent seeds** per condition (e.g. 42, 43, 44).
   - **Report Claim:** Section 18 of [`EXPERIMENTAL_CONDITIONS_IMPLEMENTATION_REPORT.md`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/docs/EXPERIMENTAL_CONDITIONS_IMPLEMENTATION_REPORT.md) claimed: `Random Seeds: Completely untouched (42, 43, 44, 45, 46).`
   - **Audit Finding:** The code accepts any integer seed and fully supports 3 seeds. The report's claim of 5 seeds is an erratum that must be noted.
2. **Transfer Historical Corpus Provisioning:**
   - **Protocol Requirement:** A pre-existing corpus of 200–300 observations from non-evaluation datasets.
   - **Audit Finding:** All transfer mechanisms (read-only enforcement, anti-leakage exclusion, SHA256 before/after verification) are implemented and functional in code, but the physical historical corpus files in `runs/transfer_corpus/` must be generated prior to executing the transfer experimental matrix.

---

## 13. Blocking Issues

**NONE.**  
All 4 ablation conditions and 3 experience modes are implemented, isolated, and verified.

---

## 14. Non-Blocking Issues

1. **Documentation Erratum in Phase 4 Report:** Correct Section 18 of [`docs/EXPERIMENTAL_CONDITIONS_IMPLEMENTATION_REPORT.md`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/docs/EXPERIMENTAL_CONDITIONS_IMPLEMENTATION_REPORT.md) to state 3 seeds instead of 5.
2. **Physical Transfer Corpus Generation:** Generate and freeze the 200–300 observation transfer corpus from separate non-evaluation datasets prior to running the transfer experiment matrix.
3. **Multi-Step Continual Inheritance Helper:** For chains longer than 2 runs ($N > 2$), optionally provide a helper to concatenate ancestral parent datasets if cumulative multi-run history is preferred over immediate parent linking.

---

## 15. Final Verdict

The StratML Phase 4 implementation satisfies all requirements of the frozen experimental protocol for ablation conditions and experience mode isolation. The scientific isolation invariants—zero cross-run contamination in Cold mode, strict evaluation dataset exclusion and SHA256 hash invariance in Transfer mode, and chronological causality in Continual mode—are fully implemented in production code and verified by the test suite.

```text
PHASE 4 COMPATIBILITY AUDIT — PASS
```
