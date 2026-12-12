# ETHOS

> [!WARNING]
> **AI-generated code, currently under review.** This port was written largely with AI coding assistants and
> has not yet been fully reviewed by its maintainers. It deliberately differs from upstream ETHOS-ARES in places
> (see "Scientific deviations" in [`IMPLEMENTATION_REPORT.md`](IMPLEMENTATION_REPORT.md)), so do not treat its
> results as a reproduction of the paper. Please report problems in the
> [issues](https://github.com/McDermottHealthAI/meds-algorithm-ethos/issues).

A dataset-agnostic port of **ETHOS-ARES** (Renc et al., "Foundation model of electronic medical records for
adaptive risk estimation", GigaScience 2025, [doi:10.1093/gigascience/giaf107](https://doi.org/10.1093/gigascience/giaf107), [arXiv:2502.06124](https://arxiv.org/abs/2502.06124); code
[ipolharvard/ethos-ares@2d54383](https://github.com/ipolharvard/ethos-ares/tree/2d54383997318eb52f3d47b5969a66fc166b71ff))
to the [MEDS algorithm contract](https://meds-algorithm.readthedocs.io/) as a `zero_shot_materialized`
algorithm: ETHOS tokenizes a patient timeline, a GPT-2 decoder learns it, and a task is answered by sampling
futures and evaluating the task on them. It runs on any MEDS dataset.

ETHOS-ARES itself (not on PyPI) is bundled unchanged from the `third_party/ethos-ares` git submodule, pinned to
the reviewed revision, without its patient-level `mimic-iv_derived.csv.gz` (see `LICENSE` for its MIT notice): its model, training loop (`ethos_train`), tokenized-dataset format,
quantization, time-interval, ICD/ATC and death-ordering code all run unchanged. This package adds the contract
glue and what dataset agnosticism needs:

- **Tokenization specs** (`src/ethos_meds/_specs/`). ETHOS-ARES's MIMIC transforms become ops that select rows
  through the dataset's predicates, with their literal maps as parameters. `generic.yaml` (default; the only
  spec MEDS-DEV runs use, so a dataset's predicates are its only dataset-specific input) is the dataset-independent
  core: role tokens followed by the rest of their code, numeric codes capped to the 200 most frequent in train,
  and every code split on `//` into per-segment tokens; `mimic_iv.yaml` reproduces ETHOS-ARES's MIMIC-IV tokenization on MEDS-MIMIC data
  (`config_file=package:mimic_iv`, with MEDS-DEV's MIMIC-IV predicates); `nwicu.yaml` is an NWICU MEDS 0.0.13
  prototype (`config_file=package:nwicu` with `_specs/nwicu_predicates.yaml`). Everything is fitted on `train` only.
- **Invariant decoding** (`_decoding.py`). Generated tokens decode to MEDS events (training source events,
  resampled per token signature, and ETHOS's hierarchical codes rebuilt through its own maps) such that
  re-tokenizing the decoded events gives back the generated tokens. Every sample is checked.
- **Task-independent sampling** (`_generation.py`): ETHOS's sampling loop at each index key, stopping at
  `MEDS_DEATH`, `TIMELINE_END` or a token budget. The task is evaluated afterwards with ACES through
  MEDS-EIC-AR's labeler (`aces-to-meds-eic-ar`), in a separate locked environment because ACES and ETHOS-ARES
  have incompatible pins (`src/ethos_meds/_aces_env/`).
- **SCOPE support** (`_scope.py`): trajectories store each key's exact prompt and every sampled token's log
  probability, so stored futures can be rescored with SCOPE (lower-variance estimates of the same probability).

```bash
pip install meds-algorithm-ethos           # from PyPI; or, from a checkout:
git clone --recurse-submodules https://github.com/McDermottHealthAI/meds-algorithm-ethos
uv sync --extra test                     # (existing clone: git submodule update --init)
uv run pytest -rs                        # local gate (synthetic data only)
python -m ethos_meds._aces               # prebuild the labeling environment (fetches public GitHub repos)
uv run ethos-meds preprocess_data --profile zero_shot_materialized external_meds_dir=/data/meds \
    external_predicates_file=MEDS-DEV/src/MEDS_DEV/datasets/MIMIC-IV/predicates.yaml \
    output_data_dir=run/data config_file=package:mimic_iv
```

See [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) for the source-element ledger, decisions and deviations, and
[docs/ETHOS_vs_MEICAR.md](docs/ETHOS_vs_MEICAR.md) for every difference from MEDS-EIC-AR.

## Python API and named command

The implementation is `src/ethos_meds/ethos_meds.py`, with configuration in `config.py`.
Both concrete classes are public package exports:

```python
from ethos_meds import ETHOS, ETHOSConfig

algorithm = ETHOS(ETHOSConfig())
```

Run typed requests through `meds_algorithm.StepRunner.run(...)` so validation, measurements and
publication apply. Calling an implementation method directly bypasses that execution contract.
After installation, the algorithm's own `ethos-meds` command runs the CLI:

```bash
ethos-meds commands --profile zero_shot_materialized
```

Dataset-agnostic port of ETHOS-ARES (Enhanced Transformer for Health Outcome Simulation) to the MEDS algorithm contract.

This repository declares the **`zero_shot_materialized`** profiles under version 4 of the minimal MEDS algorithm
contract. The contract standardizes MEDS input, command meanings and arguments, artifact envelopes,
final predictions, measurements, MEDS-DEV packaging, and operational interfaces. The algorithm owns every
computational choice and every intermediate payload.

## Algorithm profile commands

- `zero_shot_materialized`: `preprocess_data → pretrain → infer_trajectories → predict_zero_shot_materialized`

```bash
ethos-meds profiles
ethos-meds commands --profile zero_shot_materialized
ethos-meds <step> --profile <profile> key=value ...
```

Each profile has `algorithms/<profile>/model.yaml`. Multiple profiles share one Python package and one
registry; select one explicitly for each run. `STUB_PROFILES` tracks implementation status separately.
Read [Software contract](SPEC.md) for exact class responsibilities and step inputs.

Intermediate artifacts may be tensors, files, databases, external-system references, or any other
implementation-owned representation. Generic tests inspect only their `manifest.yaml` envelopes. They
must not assume batches, Lightning, PyTorch, Parquet intermediate data, or iteration order.

## Profile runner (prototype)

Install `uv sync --extra orchestration --extra test`, then fill the input paths and new output directory
in `configs/runs/run.yaml`. Algorithm settings belong under `algorithm`; core validates them using
this repository's concrete Config class.

```bash
uv run ethos-meds run --dry-run
uv run ethos-meds run execution=local
# Use a NEW output_dir and configure your cluster's resources before submission:
uv run ethos-meds run execution=slurm output_dir=/runs/new-cluster-run
```

A dry run prints all resolved arguments, paths, configuration and resources without writing files or
submitting jobs. Local execution uses fresh subprocesses; Submitit submits separate dependent SLURM
jobs. See the [shared runner guide](https://meds-algorithm.readthedocs.io/en/latest/running/#profile-runner-prototype)
for stage subsets, artifact reuse, resource configuration and prototype limitations. The existing
per-step CLI and shell launcher remain available for comparison. This prototype does not implement
Hydra multirun, multi-node training or checkpoint/resume.

## Publishing this algorithm

Follow [the release guide](RELEASING.md) for package metadata, one-time PyPI Trusted Publisher setup,
installed-wheel checks, and version-tag publication. All profiles ship in the `meds-algorithm-ethos`
distribution. Tests run in CI; publishing is an explicit workflow dispatch after implementation.

## Inputs and predicates

- `external_meds_dir` is the standard MEDS dataset boundary.
- `external_index_dir` supplies only `(subject_id, prediction_time)` to inference and scoring.
- `external_labels_dir` supplies permitted training targets or explicit in-context examples.
- `external_evaluation_labels_dir`, when supplied, is used only to attach truth after scores are fixed.
- `external_predicates_file` supplies dataset-specific predicates when useful. For MIMIC-IV, reuse the
  predicates from MEDS-DEV. This repository decides whether and how to interpret them.

A command that consumes predicates records their absolute path and SHA-256 digest in its manifest.
Predicates do not imply a standard feature representation.

## Implementing the algorithm

Read [AGENTS.md](AGENTS.md), [SPEC.md](SPEC.md), and
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) completely before changing implementation
files. The implementation source recorded when this repository was generated is:

```text
Paper: Renc et al., ETHOS-ARES (GigaScience 2025, doi:10.1093/gigascience/giaf107; arXiv 2502.06124); Code: https://github.com/ipolharvard/ethos-ares@2d54383997318eb52f3d47b5969a66fc166b71ff
```

The algorithm-owned surface is `src/ethos_meds/ethos_meds.py` (the typed algorithm), `src/ethos_meds/config.py`
(its immutable configuration), `algorithms/<profile>/model.yaml`, and
`tests/e2e.py`. Implement the selected profile methods, define exact intermediate compatibility checks in
`validate_inputs`,
finalize MEDS-DEV command strings, and complete the report. Remove a profile from `STUB_PROFILES` only after it runs end to end. Complete every declared profile.

For each generated test and its purpose, read [the test guide](docs/TESTING.md).

## Configuration and execution ownership

Declare typed fields/defaults in `ETHOSConfig`, with `validate()` for constraints. Pass
`config_file=/path/config.yaml` to a step for a JSON/YAML values mapping; unknown fields fail. Core saves
the complete resolved config and original typed request as `config.json` and `request.json` in each
published artifact. These JSON envelopes can be reloaded with the corresponding explicit classes.

Algorithm methods receive typed requests, write payloads into `request.output.directory` (staging), and
return `PayloadMetadata`. `create_repository().run(...)` constructs a fresh algorithm and delegates to
core's runner. It owns measurements, prediction validation, optional post-score truth attachment,
metadata and publication. Never publish from inside algorithm methods or write the reserved metadata files.
Reopen fitted artifacts on each step. Test config/request round trips and execution in a fresh process.

## Verification

```bash
uv run pytest -rs
uv run pytest -m meds_dev -rs
uv run pytest -m real_data -rs
```

- The default suite runs the local end-to-end adapter and contract tests.
- `meds_dev` registers `algorithms/<profile>/model.yaml`, installs this repository from `requirements.txt` in an isolated
  environment, and executes MEDS-DEV's real command slots.
- `real_data` runs the full selected algorithm profile on the MEDS-DEV MIMIC-IV demo, the pinned
  `mortality/in_icu/first_24h` task, and MEDS-DEV's
  MIMIC predicates. Set `MEDS_DEMO_DIR` to reuse an existing demo and `MEDS_DEV_DIR` to reuse a checkout.

Automatic provisioning pins MEDS-DEV PR #330's tested commit, which has the `{predicates_path}`
passthrough (PR #325) and the
`{task_criteria_path}` passthrough this zero-shot algorithm needs. Set `MEDS_DEV_REF` to use another
revision containing those capabilities. A checkout supplied through `MEDS_DEV_DIR` is checked and fails
clearly if it cannot populate them.

Both integration tiers explicitly `algorithm_stub`-skip until implementation is complete. A completed port
must have zero `algorithm_stub` skips and must account for every other skip using `-rs` output.

These commands are gates, not an unordered checklist. Follow the canonical staged workflow in
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md): local, MEDS-DEV, pre-demo report and human
review, MIMIC-IV demo, demo report and human review, authorized full-data run, then final report and GitHub
synchronization. Full-data cluster jobs run only from a clean, pushed commit and use the reviewed shared
task bundle for the selected dataset (for example, MIMIC-IV or NWICU in MEDS format), built upstream from
clinical ACES tasks or randomly sampled code-by-horizon tasks. The provided `real_data` test remains the MIMIC-IV demo regardless of that choice.

Final predictions must conform to MEDS evaluation, contain unique `(subject_id, prediction_time)` keys,
and exactly cover the requested evaluation index. Tests compare the actual key sets; self-reported manifest
counts are not accepted as evidence. Row order is never an association mechanism.

## Measurements

Every command manifest records monotonic wall time and sampled live process-tree memory. On Linux, peak
PSS from `/proc/*/smaps_rollup` is the primary comparison metric; aggregate RSS is retained as a
diagnostic. The measurement method and sampling interval are explicit. GPU measurements and SLURM
`MaxRSS`, when available, are separate metrics. Missing measurements are `null`; observed zero is `0`.
Time and memory are evidence, not portable test thresholds.

## Cluster execution and GitHub communication

```bash
$EDITOR slurm/config.sh
PROFILE=zero_shot_materialized ./slurm/submit.sh --dry-run
PROFILE=zero_shot_materialized ./slurm/submit.sh
scripts/github-sync.sh <run-id>
```

SLURM follows the selected algorithm profile and chains stages by successful dependencies. Structured evidence belongs
under `runs/<run-id>/`; raw logs, datasets, checkpoints, and credentials do not. GitHub synchronization
pushes a `runs/ethos_meds/<run-id>` branch and optionally opens a draft PR. A failed push leaves the
result committed and recoverable locally.
