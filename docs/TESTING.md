# Tests in an algorithm repository

This guide explains the acceptance tests generated with every algorithm repository. It is independent
of the shared package's unit tests and of the template's rendering tests. Algorithms must implement their
own scientific checks; generic contract checks cannot prove fidelity to a paper or clinical validity.

## Running and interpreting tests

```bash
uv sync --extra test
uv run pytest -rs
uv run pytest -m meds_dev -rs
uv run pytest -m real_data -rs
```

The default run does not authorize or provision clinical data or cluster work. `meds_dev` explicitly opts
in to the isolated MEDS-DEV integration; `real_data` opts in to the MIMIC-IV demo. Follow the approval gates
in the implementation guide before the demo or a full-data run. Marked integration fixtures can skip if
not explicitly selected. Every `algorithm_stub` skip identifies unfinished implementation, not success.
The primary-behavior placeholder intentionally **fails**, including in a freshly generated repository.

## Shared acceptance suite and local adapters

`tests/test_conformance.py` inherits eight acceptance checks from
`meds_algorithm.conformance.suite.AlgorithmConformanceTests`. Their implementation and
[what/why inventory](https://meds-algorithm.readthedocs.io/en/latest/reference/tests/#downstream-acceptance-suite)
live in the shared package. The matching installed inventory is available in Python through
`meds_algorithm.spec.validation_guide()`.

`tests/conftest.py` supplies an `AlgorithmCase` fixture and a `profile` fixture parametrized from
`create_repository().profiles`. Supply representative concrete configurations, including required
constructor arguments. Reuse `profile` in local scientific tests. There is no second profile list
in the test wiring and no automatically loaded pytest plugin.

`tests/e2e.py` remains algorithm-owned: implement `run_e2e`, `fitted_codes` and
`prepare_meds_dev_run`. Honor external input overrides and read fitted features from saved artifacts.
Keep the shared acceptance methods inherited rather than overriding them to suppress failures.
Updating the pinned `meds-algorithm[conformance]` dependency updates their checks without regenerating
this repository; rerun acceptance after every such update.

`tests/test_primary_behavior.py::test_primary_behavior` remains a required failing placeholder.
Replace it with positive-signal and shuffled-label control runs of the real algorithm, proving that
the signal reaches its actual features. It runs for every registered profile, including stubs.
Structural conformance cannot establish scientific behavior or fidelity to a paper.

## Distribution checks

`bash scripts/check_distribution.sh` builds a wheel from the source archive, checks its metadata and
installs it in an isolated environment. `tests/wheel_smoke.py` verifies public imports, CLI profile/command
discovery and packaged run/profile YAMLs outside the checkout. With `--orchestration`, it also verifies
the installed runner resolves a preprocessing plan without creating outputs. Extend it with representative
config overrides when the concrete algorithm has required configuration fields. These checks catch missing
files/dependencies; they do not execute or validate the scientific algorithm.

`scripts/check_release.py` additionally rejects missing license/repository metadata, direct URL
dependencies, unfinished declared profiles and mismatched GitHub release tags. The publication workflow
also requires a committed lockfile and a tag on main history. See the generated `RELEASING.md` guide.

## Algorithm-specific tests to add

The shared suite checks temporal cutoffs from outside: a rerun with every evaluated future rewritten must
reproduce predictions bit for bit, and a null world (future independent of the past) must give chance-level
held-out AUROC. These see only predictions on the exercised fixture. Add source-backed tests for numerical
behavior, internal temporal cutoffs (for example, that inputs and states at T are unchanged by events after T), feature selection, frozen pretrained
weights where applicable, payload compatibility, configuration effects and fresh-process reconstruction.
Neural configuration tests should prove that capacity, learning rate, batch size, weight decay and dropout
control the intended code. The generated config round-trip test alone does not prove that.

Keep a short what/why entry here for each added scientific test. Report exact pass/skip counts and
explain remaining skips. Completing another profile must not mask missing evidence in an existing one.

## ETHOS-specific tests

All run on synthetic data only, single-threaded on CPU (`tests/conftest.py` sets `OMP_NUM_THREADS=1`; test
models are overhead-bound, so this is faster and keeps runs reproducible).

| Test | What it checks | Why |
|---|---|---|
| `tests/test_primary_behavior.py` | A pattern learned in pretraining (`SIGNAL//POS` → `OUTCOME//EVENT` an hour later) raises the zero-shot probability of "outcome within 3h" for histories ending on the signal; the shuffled control shows no gap. | ETHOS's claim: tasks are answered by sampling futures from a model of patient timelines. |
| `tests/grammar/test_pipeline.py` | ETHOS trained end to end on a pattern grammar (after MEDS-EIC-AR's grammar tests) generates grammar-valid futures: greedy 100%, sampled ≥ 90%; ETHOS's time tokens follow the hourly spacing; decoded MEDS events re-tokenize to the sampled tokens (every failure is flagged ill-formed); a permuted grammar rejects the output. | Generation, the sliding window, decoding and the ill-formed-stream accounting on known ground truth. |
| `tests/grammar/test_in_process.py` | ETHOS's `GPT2LMNoBiasModel` + this port's `Sampler` with an 8-token window: ~40 slides per sample keep the static context and stay grammar-valid; per-generator-seed reproducibility. | The sampling loop itself, isolated from MEDS. |
| `tests/grammar/test_scope.py` | Rebuilding every step's input from `prompts.parquet` reproduces the sampler's log probabilities (< 1e-3); SCOPE and Monte Carlo agree in mean, SCOPE has lower variance. | SCOPE rescoring of stored trajectories must use the sampler's exact contexts. |
| `tests/test_tokenization.py` | The MIMIC-IV spec yields ETHOS-ARES's token families and rules (admission/discharge attributes, HCFA DRGs and `DRG//UNKNOWN`, ICD-9→10 and ICD/ATC hierarchies, blood pressure and decile tokens, static context, death before discharge, the `EW EMER.` quirk); statistics are train-only; decode → re-tokenize is the identity on tokenizer output for both specs. | Fidelity to ETHOS-ARES's tokenization and the decoding-invariance requirement. |
| `tests/test_config.py` | Validation; capacity → width mapping; settings reach ETHOS's training arguments and the trained architecture; generation settings may differ from the pretrained model's but model settings may not; a fresh CLI process reproduces in-process trajectories. | Contract configuration requirements and the documented compatibility override. |
