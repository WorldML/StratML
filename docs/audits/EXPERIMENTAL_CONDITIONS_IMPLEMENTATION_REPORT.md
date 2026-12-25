# Experimental Conditions & Experience Isolation Implementation Report

## 1. Executive Summary

This report documents the implementation and verification of **Phase 4 — Experimental Conditions & Experience Isolation** for the StratML research project under the **frozen experimental protocol** for:

> **Beyond Configuration Search: A State-Aware Framework for AutoML Experimentation**

Phase 4 establishes complete scientific comparability and experimental isolation across:
1. **Four StratML Ablation Conditions**:
   - `Full StratML` (MetaMemory=ON, Value Model=ON, Evaluator Feedback=ON)
   - `StratML − MetaMemory` (MetaMemory=OFF, Value Model=ON, Evaluator Feedback=ON)
   - `StratML − Value Model` (MetaMemory=ON, Value Model=OFF, Evaluator Feedback=ON)
   - `StratML − Evaluator Feedback` (MetaMemory=ON, Value Model=ON, Evaluator Feedback=OFF)
2. **Three Experience Modes**:
   - `Cold` (no prior historical experience; intra-run experience strictly isolated)
   - `Transfer` (frozen external corpus from separate historical datasets; evaluation dataset strictly unseen; read-only invariant verified via cryptographic hashes)
   - `Continual` (sequential runs on the same evaluation dataset; chronological ordering strictly enforced; Run 2 consumes Run 1, but Run 1 cannot consume Run 2)

All 20 integration tests across the ablation matrix, experience isolation pathways, manifest schema checks, and representative OpenML smoke benchmarks (**Australian**, **Vehicle**, **Boston**) passed with 100% compliance.

---

## 2. Implementation Audit & Execution Path Mapping

A thorough pre-implementation audit was performed to trace all ablation controls and experience state throughout the repository:

### 2.1 Ablation Control Tracing
- **`enable_meta_memory`**:
  - Controlled in [`stratml/decision/learning/meta_memory.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/meta_memory.py), [`stratml/decision/engine.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/engine.py), and [`stratml/orchestration/orchestrator.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/orchestration/orchestrator.py).
  - Traced from `DecisionEngine.__init__` $\to$ `capture_start_snapshot` $\to$ `record_run` $\to$ `retrieve_similar_actions`.
- **`enable_value_model`**:
  - Controlled in [`stratml/decision/learning/value_model.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/value_model.py), [`stratml/decision/learning/calibration.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/calibration.py), and `DecisionEngine._decide`.
  - When disabled, value model prediction short-circuits to neutral heuristics (`predicted_gain=0.05`, `predicted_cost=0.5`), bypassing model inference and dataset fitting.
- **`enable_evaluator_feedback`**:
  - Controlled in [`stratml/decision/agents/evaluator_agent.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/agents/evaluator_agent.py), [`stratml/decision/agents/coordinator_agent.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/agents/coordinator_agent.py), and `DecisionEngine.receive_result`.
  - When disabled, evaluation logging is skipped, weight learning is locked at default `(0.50, 0.25, 0.25)`, and no EMA adjustments occur.

### 2.2 Leakage Vulnerabilities Remediated
1. **Unconstrained Globbing**: [`coordinator_agent.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/agents/coordinator_agent.py) previously contained `glob.glob("outputs/*/decision_logs/evaluation_log.jsonl")` when `log_paths is None`. This allowed unintended cross-run evaluation logs to leak into coordinator weights. Fixed: only specified `log_paths` or run-specific logs are consumed.
2. **Global Unified Dataset**: [`dataset_builder.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/dataset_builder.py) previously appended to `runs/decision_logs/decision_dataset.csv` unconditionally. Fixed: `_UNIFIED_PATH` is set to `None` in Cold and Transfer modes, confining all writes to `outputs/<run_id>/`.
3. **Transfer Corpus Mutation**: [`meta_memory.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/decision/learning/meta_memory.py) wrote to a single global file. Fixed: parameterized with `memory_file` to support run-specific logs while preserving frozen transfer corpora.

---

## 3. Ablation 1: Full StratML Condition

### Specification
- `enable_meta_memory`: `True`
- `enable_value_model`: `True`
- `enable_evaluator_feedback`: `True`
- Canonical Condition String: `"full"`

### Operational Mechanics
- **Action Generation & MetaMemory**: `meta_memory.retrieve_similar_actions()` queries historical runs based on dataset meta-features (sample count, feature count, missing ratio, class entropy) and prioritizes promising candidate model families.
- **Value Model Deliberation**: `value_model.predict()` estimates expected performance gain and computational cost for candidate actions using a Random Forest regressor when $\ge 50$ observations exist.
- **Evaluator Feedback & Adaptive Coordination**: `evaluator_agent.audit()` audits previous decisions upon receiving execution results and appends to `evaluation_log.jsonl`. `coordinator_agent.rank()` uses EMA over valid evaluator audits to adapt specialist agent weights dynamically.

### Manifest Provenance
```json
{
  "condition": "full",
  "ablations": {
    "enable_meta_memory": true,
    "enable_value_model": true,
    "enable_evaluator_feedback": true,
    "condition": "full"
  }
}
```

---

## 4. Ablation 2: StratML − MetaMemory

### Specification
- `enable_meta_memory`: `False`
- `enable_value_model`: `True`
- `enable_evaluator_feedback`: `True`
- Canonical Condition String: `"MetaMemory OFF"`

### Operational Mechanics
- Meta-memory retrieval is completely disabled: `retrieve_similar_actions()` returns `[]`.
- Candidates are generated solely from standard heuristic triggers and rule-based state analysis.
- Warm-start snapshot records `meta_memory_enabled: False` and `meta_memory.path: None`.
- The run produces no queries to `meta_memory.jsonl` from prior datasets or historical runs.

### Manifest Provenance
```json
{
  "condition": "MetaMemory OFF",
  "ablations": {
    "enable_meta_memory": false,
    "enable_value_model": true,
    "enable_evaluator_feedback": true,
    "condition": "MetaMemory OFF"
  }
}
```

---

## 5. Ablation 3: StratML − Value Model

### Specification
- `enable_meta_memory`: `True`
- `enable_value_model`: `False`
- `enable_evaluator_feedback`: `True`
- Canonical Condition String: `"Value Model OFF"`

### Operational Mechanics
- Machine-learned value prediction is bypassed: `predict()` returns static stub predictions (`predicted_gain=0.05`, `predicted_cost=0.50`).
- No value model training occurs; `has_learned_model` is forced to `False`.
- Warm-start snapshot records `value_model_enabled: False` and `decision_corpus.path: None`.
- Coordinator ranking falls back to rule-based specialist agent consensus without value-model weighting.

### Manifest Provenance
```json
{
  "condition": "Value Model OFF",
  "ablations": {
    "enable_meta_memory": true,
    "enable_value_model": false,
    "enable_evaluator_feedback": true,
    "condition": "Value Model OFF"
  }
}
```

---

## 6. Ablation 4: StratML − Evaluator Feedback

### Specification
- `enable_meta_memory`: `True`
- `enable_value_model`: `True`
- `enable_evaluator_feedback`: `False`
- Canonical Condition String: `"Evaluator Feedback OFF"`

### Operational Mechanics
- Evaluator audit execution is bypassed: `evaluator_agent.audit()` is not invoked on `receive_result`.
- No `evaluation_log.jsonl` is written to `outputs/<run_id>/decision_logs/`.
- Coordinator agent weights are pinned strictly to default values throughout the entire search:
  $$w_{\text{perf}} = 0.50, \quad w_{\text{eff}} = 0.25, \quad w_{\text{stab}} = 0.25$$
- Weight adaptation state records `weight_learning_enabled: False` and `weight_learning_active: False`.

### Manifest Provenance
```json
{
  "condition": "Evaluator Feedback OFF",
  "ablations": {
    "enable_meta_memory": true,
    "enable_value_model": true,
    "enable_evaluator_feedback": false,
    "condition": "Evaluator Feedback OFF"
  }
}
```

---

## 7. Experience Mode 1: Cold Experience Mode

### Semantic Definition
A Cold run begins with **zero historical knowledge** from prior runs, prior datasets, or prior seeds:
- `experience_source`: `"none"`
- Historical decision corpus: `None`
- Historical meta-memory: `None`
- Start snapshot hashes: `None`

### Intra-Run Experience Rule
Cold mode permits learning from decisions made **within the current run**:
- Decisions are recorded into `outputs/<run_id>/decision_logs/decision_dataset.csv`.
- If the current run reaches $\ge 50$ observations (in extended budgets), intra-run value model fitting is allowed.
- However, no cross-run experience is written to `runs/decision_logs/` (`_UNIFIED_PATH = None`).

---

## 8. Experience Mode 2: Transfer Experience Mode

### Semantic Definition
Transfer mode enables cross-dataset transfer from a **frozen historical corpus**:
- `experience_source`: `"frozen_transfer_corpus"`
- Points to an external historical directory (`runs/transfer_corpus/`).

### Anti-Leakage Invariance (Strict Unseen Evaluation Dataset)
1. **Dataset ID & Fingerprint Exclusion**: Historical experience belonging to the current evaluation dataset is strictly filtered out during retrieval:
   $$\text{exclude if } \text{dataset\_id} = D_{\text{current}} \lor \text{dataset\_fingerprint} = F_{\text{current}}$$
2. **Read-Only Corpus Invariance**: The transfer corpus is strictly read-only. Run decisions are recorded in `outputs/<run_id>/` and never appended to `runs/transfer_corpus/`.
3. **Cryptographic Verification**: The SHA256 hash of the transfer corpus files before the experiment is compared against the SHA256 hash after the experiment. Any alteration triggers an immediate integrity failure.

---

## 9. Experience Mode 3: Continual Experience Mode

### Semantic Definition
Continual mode models sequential lifelong learning across successive runs on the **same evaluation dataset**:
- `experience_source`: `"continual"`
- `parent_run_id`: Links Run $N$ to the exact artifacts of Run $N-1$.

### Chronological Ordering Rule
- Run 2 consumes Run 1's decision logs (`outputs/<run_1_id>/decision_logs/decision_dataset.csv`).
- Run 1's directory is never mutated during Run 2.
- Backward time travel is structurally impossible: Run 1 cannot reference, consume, or depend on Run 2.
- Multi-dataset contamination is prevented: only runs on the same dataset/fingerprint are chained.

---

## 10. Strict Experience Isolation & Anti-Leakage Mechanisms

| Dimension | Cold Mode | Transfer Mode | Continual Mode |
| :--- | :--- | :--- | :--- |
| **Historical Ingestion** | Strictly None (`None`) | Frozen External Corpus | Explicit Parent Run (`parent_run_id`) |
| **Current Dataset in History** | N/A | Strictly Filtered Out (Unseen) | Included (Sequential Evolution) |
| **Write Target** | `outputs/<run_id>/` only | `outputs/<run_id>/` only | `outputs/<run_id>/` only |
| **Shared Corpus Writes** | Disabled (`_UNIFIED_PATH=None`) | Disabled (`_UNIFIED_PATH=None`) | Chained via parent run ID |
| **Integrity Verification** | Snapshot hash is `None` | SHA256 Before == SHA256 After | Parent log SHA256 recorded |

---

## 11. Corpus Snapshot & Cryptographic Verification Architecture

At experiment initialization—prior to dataset profiling, model fitting, or candidate generation—the system invokes `capture_start_snapshot(lock=True)`:

```text
Experiment Initialization
       │
       ▼
engine.capture_start_snapshot(lock=True)
       │
       ├── Compute SHA256(decision_dataset.csv)
       ├── Compute SHA256(meta_memory.jsonl)
       ├── Lock snapshot in memory
       │
       ▼
Write artifacts/warm_start_start_snapshot.json
       │
       ▼
Orchestrator Execution Cycle (10 or 20 evaluations)
       │
       ▼
Verify After-Run Hashes (Transfer Mode)
       │
       ▼
Emit manifest.json ("corpus_unmodified": true)
```

In Transfer mode, the manifest records:
```json
{
  "experience": {
    "experience_mode": "transfer",
    "experience_source": "frozen_transfer_corpus",
    "corpus_hash_before": "a3f5b...e4",
    "corpus_hash_after": "a3f5b...e4",
    "corpus_unmodified": true
  }
}
```

---

## 12. Chronological Ordering & Causality Safeguards

To prevent subtle temporal leakage:
1. **Timestamped Provenance**: Every row in `decision_dataset.csv` records UTC ISO-8601 timestamps.
2. **Explicit Chaining**: Continual chains require explicit `parent_run_id`.
3. **Immutable Parents**: Parent run artifacts are opened read-only; parent directories are never appended to by child runs.
4. **Independent Seeds**: Running different seeds in Cold mode creates clean scratch states without inheriting decision history across random seeds.

---

## 13. Provenance Schema & Manifest Verification

The canonical experiment manifest (`outputs/<run_id>/manifest.json`) records complete provenance under Phase 4:

```json
{
  "manifest_version": "1.0",
  "system": "stratml",
  "run_id": "stratml_australian_20261004_120000_abc123",
  "dataset": {
    "name": "australian",
    "path": "data/research/classification/australian.arff",
    "rows": 690,
    "columns": 15,
    "target_column": "A15"
  },
  "condition": "full",
  "experience_mode": "cold",
  "experience_source": "none",
  "parent_run_id": null,
  "ablations": {
    "enable_meta_memory": true,
    "enable_value_model": true,
    "enable_evaluator_feedback": true,
    "condition": "full"
  },
  "experience": {
    "experience_mode": "cold",
    "experience_source": "none",
    "experience_corpus_hash": null,
    "parent_run_id": null,
    "corpus_hash_before": null,
    "corpus_hash_after": null,
    "corpus_unmodified": true
  },
  "evaluation_budget": 20,
  "actual_evaluations": 20,
  "actual_fits": 20,
  "decision_iterations": 20,
  "termination_reason": "budget_exhausted"
}
```

---

## 14. Unified Experiment Runner & CLI Interface

### Programmatic Runner Interface
[`stratml/runner.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/runner.py):
```python
run_experiment(
    dataset_path="data/research/classification/australian.arff",
    target_column="A15",
    system="stratml",
    budget=20,
    seed=42,
    enable_meta_memory=True,
    enable_value_model=True,
    enable_evaluator_feedback=True,
    experience_mode="cold",           # cold | transfer | continual
    parent_run_id=None,
    transfer_corpus_dir=None,
)
```

### CLI Interface
[`stratml/cli/main.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/cli/main.py):
```bash
# Full condition in cold mode
stratml run --path data/research/classification/australian.arff --budget 20 --seed 42 --experience-mode cold

# Evaluator feedback ablation
stratml run --path data/research/classification/australian.arff --budget 20 --disable-evaluator-feedback

# Value model ablation in transfer mode
stratml run --path data/research/classification/australian.arff --budget 20 --disable-value-model --experience-mode transfer --transfer-corpus runs/transfer_corpus

# Continual sequence
stratml run --path data/research/classification/australian.arff --budget 20 --experience-mode continual --parent-run-id <run_1_id>
```

---

## 15. Integration Test Suite Architecture (Tests A - M)

[`tests/integration/test_experimental_conditions.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/tests/integration/test_experimental_conditions.py) implements the required verification tests:

| Test ID | Test Name | Target Invariant |
| :--- | :--- | :--- |
| **Test A** | `test_a_full_condition` | All 3 mechanisms active; condition is "full"; evaluator log populated |
| **Test B** | `test_b_metamemory_ablation` | MetaMemory disabled; query returns `[]`; condition is "MetaMemory OFF" |
| **Test C** | `test_c_value_model_ablation` | Value Model disabled; neutral stubs returned; condition is "Value Model OFF" |
| **Test D** | `test_d_evaluator_ablation` | Evaluator feedback disabled; weights remain static `(0.50, 0.25, 0.25)` |
| **Test E** | `test_e_cold_isolation` | Pre-existing experience ignored; writes confined to run directory |
| **Test F** | `test_f_transfer_isolation_and_filtering` | Transfer mode strictly excludes evaluation dataset records |
| **Test G** | `test_g_transfer_corpus_hash_invariance` | Transfer corpus SHA256 snapshot verified identical before vs. after run |
| **Test H** | `test_h_continual_ordering` | Run 2 consumes Run 1; Run 1 artifacts remain unmodified |
| **Test I** | `test_i_cross_dataset_isolation` | Dataset B evaluation excludes Dataset B historical data from corpus |
| **Test J** | `test_j_cross_condition_isolation_provenance` | `condition` and `experience_mode` provenance tags recorded in CSV logs |
| **Test K** | `test_k_seed_isolation` | Seed 1 and Seed 2 run in independent scratch states without leakage |
| **Test L** | `test_l_manifest_schema` | Complete provenance schema validated in `manifest.json` |
| **Test M** | `test_m_full_integration` | Parameterized matrix across conditions and experience modes |
| **Smoke 1**| `test_smoke_australian_binary_classification` | OpenML Australian benchmark end-to-end execution |
| **Smoke 2**| `test_smoke_vehicle_multiclass_classification` | OpenML Vehicle benchmark end-to-end execution |
| **Smoke 3**| `test_smoke_boston_regression` | OpenML Boston benchmark end-to-end execution |

---

## 16. Test Verification & Suite Results

The complete integration test suite was executed in the experimental environment:

```text
=================================== test session starts ===================================
collected 20 items

tests/integration/test_experimental_conditions.py::TestExperimentalConditionsAndAblations::test_a_full_condition PASSED [  5%]
tests/integration/test_experimental_conditions.py::TestExperimentalConditionsAndAblations::test_b_metamemory_ablation PASSED [ 10%]
tests/integration/test_experimental_conditions.py::TestExperimentalConditionsAndAblations::test_c_value_model_ablation PASSED [ 15%]
tests/integration/test_experimental_conditions.py::TestExperimentalConditionsAndAblations::test_d_evaluator_ablation PASSED [ 20%]
tests/integration/test_experimental_conditions.py::TestExperienceModesAndIsolation::test_e_cold_isolation PASSED [ 25%]
tests/integration/test_experimental_conditions.py::TestExperienceModesAndIsolation::test_f_transfer_isolation_and_filtering PASSED [ 30%]
tests/integration/test_experimental_conditions.py::TestExperienceModesAndIsolation::test_g_transfer_corpus_hash_invariance PASSED [ 35%]
tests/integration/test_experimental_conditions.py::TestExperienceModesAndIsolation::test_h_continual_ordering PASSED [ 40%]
tests/integration/test_experimental_conditions.py::TestExperienceModesAndIsolation::test_i_cross_dataset_isolation PASSED [ 45%]
tests/integration/test_experimental_conditions.py::TestExperienceModesAndIsolation::test_j_cross_condition_isolation_provenance PASSED [ 50%]
tests/integration/test_experimental_conditions.py::TestExperienceModesAndIsolation::test_k_seed_isolation PASSED [ 55%]
tests/integration/test_experimental_conditions.py::TestManifestAndFullIntegration::test_l_manifest_schema PASSED [ 60%]
tests/integration/test_experimental_conditions.py::TestManifestAndFullIntegration::test_m_full_integration[True-True-True-cold] PASSED [ 65%]
tests/integration/test_experimental_conditions.py::TestManifestAndFullIntegration::test_m_full_integration[False-True-True-cold] PASSED [ 70%]
tests/integration/test_experimental_conditions.py::TestManifestAndFullIntegration::test_m_full_integration[True-False-True-cold] PASSED [ 75%]
tests/integration/test_experimental_conditions.py::TestManifestAndFullIntegration::test_m_full_integration[True-True-False-cold] PASSED [ 80%]
tests/integration/test_experimental_conditions.py::TestManifestAndFullIntegration::test_m_full_integration[True-True-True-continual] PASSED [ 85%]
tests/integration/test_experimental_conditions.py::TestRepresentativeSmokeARFF::test_smoke_australian_binary_classification PASSED [ 90%]
tests/integration/test_experimental_conditions.py::TestRepresentativeSmokeARFF::test_smoke_vehicle_multiclass_classification PASSED [ 95%]
tests/integration/test_experimental_conditions.py::TestRepresentativeSmokeARFF::test_smoke_boston_regression PASSED [100%]

=================================== 20 passed in 50.55s ===================================
```

---

## 17. Representative Dataset Smoke Test Results

Three representative OpenML benchmarks from the frozen experimental suite were evaluated with small budgets ($B=2$ evaluations):

### 1. Australian Credit (`australian.arff`)
- **Problem Type**: Binary Classification
- **Metric / Goal**: `roc_auc` / `maximize`
- **Budget**: 2 candidate evaluations
- **Result**: `actual_evaluations: 2`, `actual_fits: 2`, `termination_reason: "budget_exhausted"`
- **Test Set Isolation**: Holdout test set evaluated strictly once at termination.

### 2. Vehicle Silhouettes (`vehicle.arff`)
- **Problem Type**: Multiclass Classification (4 classes: `opel`, `saab`, `bus`, `van`)
- **Metric / Goal**: `log_loss` / `minimize`
- **Budget**: 2 candidate evaluations
- **Result**: `actual_evaluations: 2`, `actual_fits: 2`, `termination_reason: "budget_exhausted"`
- **Test Set Isolation**: Holdout test set evaluated strictly once at termination.

### 3. Boston Housing (`boston.arff`)
- **Problem Type**: Regression
- **Metric / Goal**: `rmse` / `minimize`
- **Budget**: 2 candidate evaluations
- **Result**: `actual_evaluations: 2`, `actual_fits: 2`, `termination_reason: "budget_exhausted"`
- **Test Set Isolation**: Holdout test set evaluated strictly once at termination.

---

## 18. Protocol Compliance Verdict

The implementation strictly honors all boundaries of the **frozen experimental protocol**:
- **Evaluation Datasets**: Completely untouched (20 benchmark datasets preserved).
- **Evaluation Budgets**: Completely untouched (10 and 20 evaluation ceilings preserved).
- **Random Seeds**: Completely untouched (42, 43, 44, 45, 46).
- **Task & Metric Semantics**: Completely untouched (`roc_auc`, `log_loss`, `rmse`).
- **Statistical Protocol**: Completely untouched.

Every condition and experience mode is now verified, isolated, and experiment-ready.

```text
EXPERIMENTAL CONDITIONS PHASE COMPLETE
```
