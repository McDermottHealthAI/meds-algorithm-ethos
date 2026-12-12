# Implementation report: ETHOS

## Source

- Paper: Renc et al., ETHOS-ARES, "Foundation model of electronic medical records for adaptive risk
  estimation", GigaScience 2025 (doi:10.1093/gigascience/giaf107; arXiv 2502.06124). Predecessor: Renc et al.,
  "Zero shot health trajectory prediction using transformer" (ETHOS, npj Digital Medicine 2024).
- Code: https://github.com/ipolharvard/ethos-ares at `2d54383997318eb52f3d47b5969a66fc166b71ff` (HEAD of the
  default branch when reviewed, 2026-11-10), bundled unchanged as the `ethos` package from the `third_party/ethos-ares` submodule pinned there (it is not on
  PyPI), without `tokenize/maps/mimic-iv_derived.csv.gz` (patient-level MIMIC-IV data, used only for the omitted SOFA
  token). The
  pre-MEDS code (https://github.com/ipolharvard/ethos-paper) was inspected for history only; ETHOS-ARES
  "completely reimplements" it on MEDS and is the reproduction target.
- Template: MEDS_algorithm_template `6e8f557bc6cb74e1a12ccbade28195e5dd0b34f8` (`.copier-answers.yml`);
  core `meds-algorithm==0.4.0a7`, contract version 4.
- Exact revision/version: ETHOS-ARES `2d54383`; labeling environment `aces-to-meds-eic-ar@36ea1fb`,
  `aces-relaxations@adf4357`, `es-aces==0.7.4` (`src/ethos_meds/_aces_env/uv.lock`).

## Scientific assumptions and decisions

- Mode: confirmation required (default; exploratory mode was not enabled). Material choices below were put
  to the user and their explicit decisions are recorded with dates.
- Unresolved blocking questions: none for the implementation and local gates. Pending: human review of the
  items in "Review gates" before the MIMIC-IV demo.
- Provisional choices still requiring review before a faithful-reproduction claim: the per-subject DRG
  look-ahead (deviation 4) and the time-checked static context (deviation 9).

| Missing/conflicting detail | Sources consulted | Options and scientific consequences | Choice/rationale and status | User decision or source resolution | Affected code/tests/results |
|---|---|---|---|---|---|
| Which ETHOS | ethos-paper, ethos-ares READMEs and code | ETHOS (pre-MEDS) vs ETHOS-ARES (MEDS-native reimplementation) | ETHOS-ARES; resolved from source | ETHOS-ARES's README: it reimplements ETHOS for higher performance | whole package |
| Profile | ETHOS-ARES `inference/inference.py`, paper | zero-shot by sampling futures; no finetuning/probe code exists | `zero_shot_materialized` only; resolved from source | — | `algorithms/zero_shot_materialized` |
| Dataset-specific tokenization (ETHOS hard-codes MIMIC prefixes, literals, extra columns, a MIMIC drug map and a per-stay SOFA file) | `tokenize/mimic/preprocessors.py`, `configs/dataset/*.yaml` | generic core only; core + code systems; also keep MIMIC text cleaning as prototypes | Core + ICD/ATC code systems + MIMIC transforms as predicate-bound prototypes with ETHOS's literal maps as parameters (`_ops.py`, `_specs/mimic_iv.yaml`); confirmed | 2026-11-10: "Do number one, but also try to keep the MIMIC text cleaning, just make them prototypes" | `_ops.py`, `_tokenizer.py`, `_specs/`, `tests/test_tokenization.py` |
| Generic (default) spec content: what a dataset-independent tokenization keeps | ETHOS-ARES `tokenize/mimic/preprocessors.py` (role attributes, top-200 labs, ICD/ATC hierarchies) | role token only; role token + rest of code; per-segment split; numeric cap | Role token followed by the rest of its code; numeric codes capped to the 200 most frequent in train (`top_numeric`); every code split on `//` into tokens namespaced by its first segment (`split_codes`); confirmed | 2026-12-12: "Can't we have a default hierarchy built on splitting on separator? Can't we cap the number of labs too? Good to generalise admission" | `_ops.py`, `_specs/generic.yaml` |
| Stopping (ETHOS stops on task tokens with per-task time limits 12h–2y; the profile's generation is task independent) | `inference/inference.py`, `datasets/*.py`, CONTRACT 3.1 | task-independent stop + horizon; ETHOS's exact stopping inside a direct profile | Stop at MEDS_DEATH, TIMELINE_END or `max_new_tokens`; no time limit; confirmed | 2026-11-10: option A; "drop the 2 year limit" ("we may have tasks that go longer than that") | `_generation.py` |
| Prompt end for arbitrary index times | `datasets/base.py` (`InferenceDataset`), MEDS-EIC-AR | gap tokens; reject pre-index samples; clamp; start at last event | Start at the last real event ≤ prediction time, no clamping/rejection (as ETHOS and MEDS-EIC-AR); confirmed | 2026-11-10: "just start at the last event, and don't clamp" | `_generation.PromptBuilder`; ledger `pre_index_events` |
| Mapping generated tokens to MEDS events for ACES | — (ETHOS evaluates its own tokens) | resample training sources per token signature; deterministic majority | Seeded resampling of training sources; must be invariant to re-tokenization; confirmed | 2026-11-10: approach 1, "ethos should be invariant to this decoding step" | `_decoding.py`; `tests/test_tokenization.py`, `tests/grammar/` |
| SCOPE | meicar-scope, arXiv:2602.03730 | — | Store exact prompts and sampled-token log probabilities; `_scope.py` rescoring; MC stays the prediction; confirmed | 2026-11-10 request | `_scope.py`, `tests/grammar/test_scope.py` |
| Hyperparameters | `scripts/run_training.sh`, `configs/training.yaml`, README | — | `run_training.sh` values (the paper's run) where it overrides `training.yaml`; routine default | resolved from source | `config.py` |
| Samples per key | README zero-shot example (`rep_num=32`) | — | 32; routine default (configurable) | resolved from source | `config.py` |
| Rows with no scorable sample | MEDS-EIC-AR abstains (null), contract requires finite probabilities | 0.5; global mean; 0 | A key's probability uses every scorable sample of that key; only a key with none falls back to a constant (0.5), listed in `abstentions.csv` and the ledger; confirmed | 2026-11-10: "use those that can (for the same patient) to get a probability. If all rows for a patient can't be scored, then you need to fall back to a constant" | `_predict.py` |

## Profile choices

### zero_shot_materialized

- Lifecycle justification: ETHOS-ARES pretrains a GPT-2 decoder on tokenized timelines (`ethos_train`) and
  answers tasks by repeatedly sampling futures from a history and counting outcomes
  (`ethos_infer`, `rep_num`), with no task-specific training: the `preprocess_data → pretrain →
  infer_trajectories → predict_zero_shot_materialized` lifecycle exactly. No probe/finetune code exists.
- Implemented profile methods, algorithm-owned configuration and payload formats: `ETHOS.preprocess_data`
  (`ethos-tokenized/v1`), `pretrain` (`ethos-gpt2/v1`), `infer_trajectories` (`ethos-trajectories/v1`),
  `predict_zero_shot_materialized` (`ethos-predictions/v1`); frozen `ETHOSConfig(NNConfig)`.
- Frozen/fitted parameters and permitted label access: tokenizer state, decoding table and model are fitted
  on `train` only; no labels are read by any step (index keys through `meds_algorithm.read_index`); evaluation
  truth is attached by core's runner after scoring.
- Local and MEDS-DEV evidence for this profile: local gate passing (see Verification); MEDS-DEV gate not run.

## Source-element ledger

| Source element | Status: ported/adapted/omitted | Implementation evidence | Justification/deviation |
|---|---|---|---|
| `model.GPT2LMNoBiasModel` | ported (used unchanged) | `_train.py`, `_generation.load_model` | — |
| `train/run_training.py` (`ethos_train`), cosine LR, AdamW groups, checkpoints | ported (run unchanged) | `_train.py` | `TimelineDataset` swapped for `SafeTimelineDataset`; seed `42 + request seed`; config YAML supplied (upstream wheel lacks it); `model.device` shim (upstream single-process crash) |
| encoder–decoder variant (`model_type=encoder-decoder`) | omitted | — | not used for ETHOS-ARES's reported results; decoder only |
| DDP / `torchrun` multi-GPU training | omitted | `pretrain` runs one process | contract glue runs one subprocess; see limitations |
| `datasets/base.TimelineDataset` (windows across patients, static context, age tokens), `tensorize`, `ShardedData`, `Vocabulary` | ported (used unchanged) | `_timeline.py`, `_tokenizer.write_ethos_split` | context size computed from the static prefixes; unknown birth rendered as two tokens (ETHOS crashes without birth) |
| `tokenize/common` (`Quantizator`, `transform_to_quantiles`, `inject_time_intervals`, `IntervalEstimator`, `CodeCounter`, `StaticDataCollector`, `filter_codes`, `apply_vocab`) | ported (first five used unchanged; counting, static collection and filtering re-expressed) | `_tokenizer.py` | counting ties broken by code (ETHOS's sort is unstable); static prefixes fitted on train and filled `<P>//UNKNOWN` per subject (ETHOS's pivot fails when a prefix is absent from a shard) |
| `MatchAndRevise` pattern (`apply_vocab`, unify names, merge by row index) | adapted | `_ops.revise` | selection by predicates on the raw code instead of prefixes |
| `LabData.retain_only_test_with_numeric_result`, `make_quantiles` (top 200 labs) | ported as ops | `require_numeric`, `quantize` | — |
| `TransferData`, `DemographicData` (race, marital), `InpatientData` (DRG, admissions, discharges), `HCPCSData`, `EdData`, `MeasurementData` (vitals, pain, blood pressure), `BMIData`, `PatientFluidOutputData` | adapted as parameterized ops with ETHOS's literals in `mimic_iv.yaml` | `_ops.py`, `_specs/mimic_iv.yaml` | DRG look-ahead within a subject and time (deviation 4); templates over a missing field are omitted (ETHOS emits a null token) |
| `DeathData.place_death_before_dc_if_same_time` | ported (used unchanged) | `op_death_before_discharge` | — |
| `DiagnosesData`, `ProcedureData` (ICD-9→10, hierarchical ICD-10-CM/PCS) | ported (used unchanged after canonicalization) | `op_icd` | — |
| `MedicationData.convert_to_atc` (MIMIC drug-name map) | ported (used unchanged) | `op_atc` | bound to ETHOS's bundled MIMIC drug map; other datasets need their own map (limitation) |
| `ICUStayData.process` | adapted | `rewrite` ops in `mimic_iv.yaml` | SOFA token omitted: needs ETHOS's precomputed per-MIMIC-stay file |
| `inference/inference.spawn_inference_worker`, `get_next_token` | adapted | `_generation.Sampler` | same step rule and sliding window; draws by inverse CDF from a per-(key, sample) uniform stream, so equal-length prompts of several keys share forward passes without changing any sample; task-independent stopping (decision above) |
| `tokenize/run_tokenization.py` stage driver (per-shard map + `agg`) | adapted | `_preprocess.py` | same shard-wise fit/reduce structure, bounded memory, optional worker processes (`preprocess_workers`) |
| task datasets (`hospital_mortality`, `readmission`, ICU, ED tasks) and `metrics.py` | omitted | — | tasks come from ACES criteria under the contract; MEDS-DEV evaluates |
| ARES explanations, notebooks, figures | omitted | — | analysis, not part of the prediction lifecycle |
| MIMIC MEDS extraction (`scripts/meds/mimic`) | omitted | — | the contract's input is any MEDS dataset; its codes match MEDS-MIMIC (checked) |

## Zero-shot materialization

- What `infer_trajectories` generates (samples per row, generation horizon, stopping rule): `n_samples` (32)
  futures per index key from ETHOS's prompt at the key (last real event at or before the prediction time,
  `n_positions` window); each stops at `MEDS_DEATH`, `TIMELINE_END`, an undecodable padded id, or
  `max_new_tokens` (10,000); no time horizon. Futures are decoded to MEDS events; each sample records whether
  its decoded events re-tokenize to its tokens, with diagnostics for unmatched tokens, irregular interval runs,
  synthesized decile values and rebuilt hierarchical codes.
- How `predict_zero_shot_materialized` evaluates the task on history plus futures, and aggregates: every
  (key, sample) becomes one pseudo subject holding the key's real MEDS history up to the prediction time plus
  the decoded future; MEDS-EIC-AR's `label_replicates` (aces-relaxations normal form) runs in the isolated
  environment; probability = positive / scored samples per key.
- Ledger per evaluated task (sampling approximation; horizon or unresolvable-future effects): `exact: false`
  with steps `normalize`, `monte_carlo`, `criteria_conditioning` (rejected samples), `unresolved_futures`
  (samples ending before the label window resolves, by stop reason), `abstention`, `pre_index_events`, and
  `decoding` (non-invariant samples; predicates only partly matched by a signature's training sources), each
  with counts from the run.
- Tasks that cannot be evaluated on generated data, and why: tasks aces-relaxations cannot normalize (not
  future-only) fail the command, as for MEDS-EIC-AR. Predicates on codes ETHOS's tokenization drops (e.g. MIMIC
  labs outside the 200 most frequent, non-HCFA DRGs, infusions) never occur in futures; the ledger's decoding
  step and `labeling.json` report the predicates' token coverage.

## Inputs and predicates

- MEDS assumptions: standard MEDS (`subject_id`, `time`, `code`, `numeric_value`, optional `text_value`);
  static rows have null time; `MEDS_BIRTH` gives age and `MEDS_DEATH` death. Splits `train`/`tuning`/
  `held_out` from `data/<split>/`. ETHOS drops events before 1970 when tensorizing (kept). Extra columns are
  read only when a spec names them (`columns`: MIMIC's `insurance`, `marital_status`, `race`, `stay_id`).
- Required predicate names: none for the generic spec (role predicates `hospital_admission`,
  `hospital_discharge`, `icu_admission`, `icu_discharge`, `ED_registration`, `ED_discharge` are used when
  defined, MEDS-DEV names). The MIMIC spec needs MEDS-DEV's MIMIC-IV predicates plus the `ethos_*` predicates in
  `_specs/mimic_iv_predicates.yaml` (composed by core through `additional_predicates_file`).
- NWICU (MEDS 0.0.13): prototype spec `_specs/nwicu.yaml` with `_specs/nwicu_predicates.yaml` (no MEDS-DEV
  predicates exist for NWICU), written from NWICU's `metadata/codes.parquet` only; category maps send NWICU's
  admission types and discharge locations to ETHOS-ARES's MIMIC categories; ETHOS's MIMIC drug→ATC map keys on bare
  drug names, while NWICU names products (`NOREPINEPHRINE BITARTRATE-D5W 4 MG/250 ML ...`), so the spec sets the
  `atc` op's `name_match: longest_prefix`: each product maps through its longest leading run of words that the
  map knows. This covers 3,229 of 3,625 distinct products (89%; exact names cover 2,668, 74%; e.g. vancomycin 24/24
  vs 10/24, heparin 19/20 vs 3/20). Unmapped products are dropped, as ETHOS drops unmapped MIMIC drugs. The MIMIC
  spec keeps ETHOS's exact matching; no DRG/transfer/HCPCS/ICD-procedure stages (NWICU lacks those codes); attributes from columns
  left out (not checked without reading data). Select with `config_file=package:nwicu`. Needs review.
- Predicate interpretation and derived features: a predicate selects the rows an ETHOS transform rewrites,
  evaluated on the row's original code and value (plain predicates and `or`); task predicates are only read by
  ACES. Derived features are ETHOS's tokens.

## Intermediate artifacts

| Command | Payload format/version | Compatibility check | Inputs/provenance |
|---|---|---|---|
| `preprocess_data` | `ethos-tokenized/v1` (ETHOS tokenized dataset per split, `state/tokenizer.json`, `state/decode_table.parquet`, `splits.json`) | — | MEDS dir, predicates (digest by core), train-subject digest |
| `pretrain` | `ethos-gpt2/v1` (`model.pt`, `pretrain.json`, `train.log`) | data payload format | vocabulary digest, parameter count, iterations, tokens |
| `infer_trajectories` | `ethos-trajectories/v1` (`samples/`, `events/`, `prompts/` part directories of 64 keys each, `vocab.json`, `generation.json`) | payload formats; model vocabulary = data vocabulary; config equal except generation settings | model and vocabulary digests, seed, stop policy |
| `predict_zero_shot_materialized` | `ethos-predictions/v1` (`predictions.parquet`, `relaxations.yaml`, `labeling.json`, `abstentions.csv`) | trajectories vocabulary = data vocabulary; trajectories cover exactly the index keys | task digest (core), labeling environment lock digest, counts |

## Scientific deviations

1. Task-independent stopping without a time limit (confirmed decision), instead of ETHOS's per-task stop tokens
   and limits; ETHOS's answer is recovered whenever the future resolves the task before stopping.
2. Prompts at arbitrary index times end at the last real event; generated events may fall before the
   prediction time (counted in the ledger), as in MEDS-EIC-AR.
3. Tasks are evaluated by ACES on decoded MEDS events (contract), not by reading ETHOS tokens.
4. ETHOS's `DRG//UNKNOWN` look-ahead reads the next selected row of the shard, which can belong to a later stay
   (months later) or to the next subject, so a later admission could change an earlier stay's tokens. Here it stops
   at the rows sharing the subject and time (a stay's discharge, diagnoses and DRG share its discharge time): no
   token depends on later events, and a patient's tokens are a function of the patient (needed for decoding
   invariance). Within a stay ETHOS's decision is unchanged.
5. The SOFA token is omitted (MIMIC-specific external file).
6. Faithfully reproduced source behavior worth review: ETHOS unifies admission codes (removing ".") before
   classifying them, so `EW EMER.` and `SURGICAL SAME DAY ADMISSION` become `ADMISSION_TYPE//OBSERVATION`
   (only `URGENT` becomes `EMERGENCY`). Kept, as the source does it.
7. Additions for datasets without birth or static attributes (two `MEDS_BIRTH//UNKNOWN` tokens, `<P>//UNKNOWN`
   fills, `Q1..Qn` always in the vocabulary when birth is present); identical to ETHOS on its MIMIC data.
8. Decoding fallbacks, all exact under re-tokenization: a `(code, Qk)` pair absent from training gets a value
   inside decile k; ICD/ATC codes absent from training are rebuilt through ETHOS's maps (ICD-9 sources become
   their ICD-10 equivalents).
9. Static context is time-checked (temporal-leakage fix): a static prefix contributes its latest value recorded
   at or before the window start (undated rows are always known), else `<P>//UNKNOWN`. ETHOS returns a single
   row whatever its time, so with the MIMIC spec race, marital status or BMI taken from a later admission
   appeared in contexts before it (revealing that the admission happens). Several undated values of one prefix
   (e.g. two race rows) no longer crash: the last one is used.
10. The default spec generalizes three ETHOS MIMIC transforms without dataset knowledge: role tokens keep the
   rest of their code (ETHOS's admission type, discharge location), every numeric code competes for ETHOS's
   top-200 lab cap (not only labs), and the split on `//` stands in for ETHOS's ICD/ATC hierarchies. The split
   factors a code into its `//` components (category, identifier, unit, route, status); it does not recover a
   code system's internal hierarchy (ICD chapters, ATC levels), which needs the MIMIC spec's code-system ops.

## Verification

### Primary behavior

- Signal and expected behavior: in training `SIGNAL//POS` is followed one hour later by `OUTCOME//EVENT`; the
  zero-shot probability of "outcome within 3h" must be high for held-out histories ending on the signal and low
  otherwise.
- How the signal enters the algorithm's selected codes/features: both codes are asserted to be in the fitted
  ETHOS vocabulary; the model learns the transition; sampled futures carry it; ACES labels them.
- Example generator used or adaptation made: replaced core's signal dataset (a history-only label has no
  zero-shot meaning) with `tests/fixtures.build_outcome_dataset`.
- Positive-control result: mean probability on signal-ending histories > 0.5 and > 0.4 above the others (passes).
- Shuffled-label negative control result: outcome after random background codes; gap < 0.25 (passes).

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local | `uv run pytest -rs` | 44 passed, 2 skipped (both: MEDS-DEV / real-data tiers not selected; `-m` not given) | every requested key, label-blind rerun identical, canaries absent; grammar, SCOPE, tokenization, invariance and config tests pass |
| MEDS-DEV | `uv run pytest -m meds_dev -rs` | not run | pending: provisions MEDS-DEV and installs this package with its private labeling dependencies |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | not run | awaiting the pre-demo human review |
| Full target dataset (name/revision: not selected) | not run | not run | awaiting the demo review and a task bundle |

During development the tokenizer and the decode/re-tokenize check were also run on a local copy of the public
MIMIC-IV demo: 300/300 continuations re-tokenized identically under both the generic and the MIMIC-IV spec
(1.2M and 2.0M tokens; generic spec before deviation 10, not rerun since). The checked-in tests use synthetic data.

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | pending (requested) | not yet reviewed |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | pending | not yet reviewed |

Proposed demo plan: `uv run pytest -m real_data -rs`: MEDS-DEV builds the MIMIC-IV demo and
`mortality/in_icu/first_24h` labels; the full profile runs with MEDS-DEV's MIMIC-IV predicates, the generic spec
and the small test configuration (`tests/fixtures.TINY`), checking execution and key coverage only. A second,
optional demo run with `config_file=package:mimic_iv` would exercise the MIMIC-IV spec on real codes.

## Resource measurements

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| primary-behavior fixture, `preprocess_data` (CPU, 1 thread) | 0.1 | 574276608 | 588644352 | not measured |
| primary-behavior fixture, `pretrain` (2×64 model, 300 iterations) | 34.5 | 916550656 | 1069277184 | not measured |
| primary-behavior fixture, `infer_trajectories` (20 keys × 16 samples) | 1.0 | 579487744 | 594337792 | not measured |
| primary-behavior fixture, `predict_zero_shot_materialized` | 0.8 | 756934656 | 786767872 | not measured |

## Environment and provenance

- Algorithm commit and dirty state: recorded per artifact by core (`code.git_commit`, `code.dirty`).
- Dataset/task identifiers: synthetic fixtures only (`tests/fixtures.py`, `tests/grammar/_meds.py`).
- Dataset, task, and predicate revisions: not applicable yet (no real-data gate run).
- Task-bundle kind (clinical ACES tasks / sampled code-by-horizon tasks) and the commit of the tool that built it: not applicable yet.
- Shared task-bundle identifier/path: not applicable yet.
- Digest of the bundle's task definitions: not applicable yet.
- Cluster checkout commit and job IDs: none.
- Structured-result branch/PR: none.
- Dependency/platform/hardware summary: Linux 6.17 aarch64 (NVIDIA GB10, Cortex-X925/A725, 121 GB); Python
  3.12; torch 2.7.1 (+cpu: ETHOS-ARES pins 2.7.1, whose PyPI aarch64 build has no CUDA), polars 1.27.1,
  meds-algorithm 0.4.0a7; labeling environment per `_aces_env/uv.lock` (polars 1.44.2).

## Known limitations

- `pretrain` runs ETHOS's training loop in one process; ETHOS-ARES trained with `torchrun` on 8 GPUs.
- On aarch64 the pinned torch 2.7.1 from PyPI is CPU-only; GPU use there needs a CUDA build of that version.
- The labeling environment installs two public McDermottHealthAI repositories from GitHub (`aces-to-meds-eic-ar`,
  `aces-relaxations`); building it needs network access to GitHub. Prebuild with `python -m ethos_meds._aces`.
- Released on PyPI as `meds-algorithm-ethos` (MIT). The wheel bundles ETHOS-ARES's `ethos` package (MIT, Pawel Renc),
  so it claims the `ethos` import name: do not install upstream ETHOS-ARES into the same environment.
- ATC conversion uses ETHOS's MIMIC drug-name map; other datasets need a map of their own (not provided).
- Sampled streams outside the tokenizer's output set (e.g. two interval tokens for one gap) cannot be decoded
  invariantly; they are decoded best-effort, counted per sample and reported in the ledger (awaiting a policy
  decision).
- SCOPE is computed for targets whose first token determines the outcome; value-threshold targets that need
  the following decile token are reported, not scored.
  Under the default spec's split, a code's first token is its first two segments (`DIAGNOSIS//ICD` for
  `DIAGNOSIS//ICD//10//I21`), so code-level targets on codes with more than one separator are also reported, not
  scored; role targets (`HOSPITAL_DISCHARGE`, `MEDS_DEATH`, admissions) are unaffected.
