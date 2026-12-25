# Phase 5 Blocker Fix Report: Auto-sklearn Silent Simulation Fallback Elimination

**Evaluation Protocol:** *"Beyond Configuration Search: A State-Aware Framework for AutoML Experimentation"*  
**Fix Type:** Narrow Methodological Blocker Corrective Implementation  
**Date:** 2026-10-04  
**Author:** Antigravity Autonomous Agent (Google DeepMind)  
**Status:** Complete  

---

## 1. Original Blocker

During the read-only Phase 5 Compatibility Audit, a severe scientific validity defect was discovered:
1. `AutoSklearnRunner.__init__` previously specified `allow_simulated: bool = True` as its default argument.
2. In `AutoSklearnRunner.resolve_python_executable()`, if the isolated Python 3.9 Auto-sklearn environment was missing, it automatically fell back to `sys.executable`.
3. In `AutoSklearnRunner.run()`, if real Auto-sklearn was not available in `sys.executable`, it automatically appended `--simulate`.
4. In `stratml/baselines/autosklearn_worker.py`, when `import autosklearn` threw `ImportError`, the `except` block caught the error and silently called `run_simulated_autosklearn(args)`.

### Scientific Hazard
Under this defect, any researcher running:
```bash
stratml run --system autosklearn --path data/research/classification/australian.arff
```
on a system without the isolated Python 3.9 environment would have **silently executed a simulated AutoML baseline** rather than real Auto-sklearn 0.15.0, corrupting benchmark results and invalidating empirical claims.

---

## 2. Exact Code Changes

### A. [`stratml/baselines/autosklearn_runner.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/baselines/autosklearn_runner.py)
- **Line 48:** Changed default argument from `allow_simulated: bool = True` to:
  ```python
  allow_simulated: bool = False
  ```
- **Lines 95–102 (`resolve_python_executable`):** Enforced that if `allow_simulated is False` and no isolated Auto-sklearn environment is located, execution raises `FileNotFoundError` immediately:
  ```python
  if self.allow_simulated or os.environ.get("STRATML_AUTOSKLEARN_MOCK") == "1":
      return sys.executable

  raise FileNotFoundError(
      "Real Auto-sklearn requires an isolated Python 3.9 environment with Auto-sklearn 0.15.0 installed.\n"
      "Run `bash scripts/setup_autosklearn_env.sh` or set STRATML_AUTOSKLEARN_PYTHON.\n"
      "Simulation is disabled by default for scientific validity. Pass allow_simulated=True or --simulate-autosklearn to explicitly opt in for testing."
  )
  ```
- **Lines 159–171 (`run`):** Enforced that even if a Python executable is resolved, `_is_real_autosklearn_available(py_exec)` must be `True`. If real Auto-sklearn is missing and `allow_simulated` is `False`, raises `FileNotFoundError` immediately rather than setting `is_simulated = True`.

### B. [`stratml/baselines/autosklearn_worker.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/baselines/autosklearn_worker.py)
- **Lines 543–553 (`main`):** Removed the automatic `ImportError` fallback.
  ```python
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
  ```
  If `--simulate` is not explicitly passed on the command line, missing Auto-sklearn produces an immediate hard failure (exit code 1) with an informative error message.

### C. [`stratml/cli/main.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/cli/main.py) & [`stratml/cli/config.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/cli/config.py) & [`stratml/cli/commands/run.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/cli/commands/run.py)
- Added testing-only CLI flag `--simulate-autosklearn` (defaults to `False`).
- Normal command:
  ```bash
  stratml run --system autosklearn ...
  ```
  STRICTLY demands the real isolated Auto-sklearn environment.

### D. [`stratml/runner.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/stratml/runner.py)
- In `run_experiment(system="autosklearn")`, `allow_simulated` defaults to `False`. Simulation is only enabled if explicitly passed in `resolved_config={"simulate_autosklearn": True}`.

---

## 3. Production Behavior vs. Explicit Simulation Behavior

| Invocation Mode | Real Environment Present | Real Environment Absent | Verdict |
| :--- | :--- | :--- | :---: |
| `stratml run --system autosklearn` | Executes real `auto-sklearn 0.15.0` | **Hard failure (`FileNotFoundError`)** | **PASSED** (Zero silent simulation) |
| `run_experiment(system="autosklearn")` | Executes real `auto-sklearn 0.15.0` | **Hard failure (`FileNotFoundError`)** | **PASSED** (Zero silent simulation) |
| `python autosklearn_worker.py ...` | Executes real `auto-sklearn 0.15.0` | **Hard failure (`RuntimeError`)** | **PASSED** (Zero silent simulation) |
| `stratml run --system autosklearn --simulate-autosklearn` | Executes simulation | Executes simulation | **PASSED** (Explicit testing opt-in) |
| `AutoSklearnRunner(allow_simulated=True)` | Executes simulation | Executes simulation | **PASSED** (Explicit testing opt-in) |

---

## 4. Tests Added & Updated

In [`tests/unit/test_autosklearn_runner.py`](file:///mnt/c/Users/Atharva%20Kulkarni/Desktop/Programming/ML%20PROJECTS/MLI%20(CLI)/multi-agent-auto-ml/tests/unit/test_autosklearn_runner.py), the new test class `TestAutoSklearnBlockerPrevention` was implemented:

1. **`test_block_1_default_runner_does_not_allow_simulation`:**  
   Proves `AutoSklearnRunner().allow_simulated is False`.
2. **`test_block_2_critical_negative_test_missing_env_fails_without_simulation` (MANDATORY):**  
   Simulates missing environment during default invocation; verifies `FileNotFoundError` is raised and NO simulated result is generated.
3. **`test_block_3_run_experiment_fails_without_explicit_simulation_opt_in`:**  
   Proves `run_experiment(system="autosklearn")` fails explicitly without an environment.
4. **`test_block_4_explicit_opt_in_enables_simulation`:**  
   Proves `allow_simulated=True` successfully enables simulation for testing.
5. **`test_block_5_worker_fails_explicitly_on_missing_autosklearn_without_simulate_flag`:**  
   Launches the worker subprocess without `--simulate`; proves it exits with non-zero status and raises `RuntimeError`.
6. **`test_block_6_worker_succeeds_when_simulate_flag_explicitly_passed`:**  
   Launches the worker subprocess with `--simulate`; proves simulation executes cleanly and returns exit code 0.
7. **Smoke Tests (`TestRepresentativeSmokeBenchmarks`):**  
   Updated with an autouse fixture that checks for the real Auto-sklearn environment. If unavailable, the smoke tests **skip cleanly** rather than simulating.

---

## 5. Protocol Impact

```text
PROTOCOL IMPACT: NO CHANGES
```
- `EXPERIMENTATION_PROTOCOL.md` was completely untouched.
- Evaluation budgets ($B \in \{10, 20\}$), seeds (`42, 43, 44`), datasets, canonical metrics, and test isolation invariants are strictly preserved.

---

## 6. Final Verdict

```text
PHASE 5 BLOCKER FIX — PASS
```

The methodological blocker has been completely eliminated. A normal `autosklearn` invocation now strictly requires the real Auto-sklearn isolated environment, and silent simulation fallback is impossible.
