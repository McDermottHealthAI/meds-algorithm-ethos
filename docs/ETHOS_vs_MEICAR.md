# ETHOS vs MEICAR: pipeline differences

Every substantial difference between this ETHOS-ARES port and MEDS-EIC-AR (MEICAR v0.5.0 preprocessing, v0.5.1
generation, as used in the FM Worth report) for the zero-shot comparison on the EveryQuery paper's 38 ICU tasks
on MIMIC-IV. Live page with results: https://claude.ai/artifact/1n82UdshbXHD6ES8cSP1nj (private).

Origin of each ETHOS behavior: **[src]** as in ETHOS-ARES (ethos-ares@2d54383); **[port]** a decision of this
port; **[cmp]** a choice made for the compute-matched comparison.

## Setup

| Setting | MEICAR | ETHOS |
|---|---|---|
| Raw data | MIMIC-IV-MEDS 0.1.2 (MIMIC-IV 3.1), MEICAR v0.5.0 preprocessing | Same raw data, ETHOS-ARES's MIMIC-IV tokenization (`config_file=package:mimic_iv`) |
| Budgets | 2.5e14 / 1e15 / 4e15 FLOPs: h 64/128/192, 4 layers, context 512 | Same budgets, widths, depth and context in ETHOS's GPT-2 architecture **[cmp]** |
| FLOPs per token | 6·(16Lh² + Vh + LhT), V = 11,958 | 6·(12Lh² + Vh + LhT), V = ETHOS's padded vocabulary |
| Contexts | 1,566 in-ICU held-out ICU admission + 24h times | Same |
| Futures | K = 20, ≤ 4,096 codes | K = 20, ≤ 4,096 tokens |
| Scoring | `tasks_paper/score_paper_meicar.py` | The same scorer, unchanged, on decoded ETHOS futures |

## Which data enter

| Aspect | MEICAR | ETHOS |
|---|---|---|
| Rare codes | Dropped unless in ≥ 1,000 patients (birth/death/admission/discharge/registration exempt) | No threshold, except labs: only the 200 most frequent kept **[src]** |
| Patients | < 10 events dropped | All kept **[src]** |
| Dropped families | None | Infusions, weight at infusion, weight, height, eGFR, procedure-event starts/ends, pharmacy starts (`MEDICATION//START`), fluid outputs **[src]** |
| Lab rows without a value | Bare code token | Dropped **[src]** |
| Extra MEDS columns | Ignored | Insurance, marital status, race from admission rows **[src]** |
| Events before 1970 | Kept | Dropped when tensorizing **[src]** (none in MIMIC-IV) |

## From an event to tokens

| Aspect | MEICAR | ETHOS |
|---|---|---|
| Codes | Verbatim, one token each | Transformed codes normalized (upper case, no `.`/`,`, spaces to `_`) **[src]** |
| Numeric values | One token per (code, train decile), value dropped | Code token + shared decile token `Q1..Q10`, train deciles **[src]** |
| Diagnoses | One token per ICD-9/ICD-10 code | ICD-9→10, then category name + chars 4–6 + suffix **[src]** |
| ICD procedures | One token per code | ICD-9→10-PCS, one token per character **[src]** |
| Medications | Pharmacy starts/stops and eMAR events incl. "Not Given" | Administered eMAR only, mapped to ATC (3 tokens per code) via ETHOS's MIMIC drug map **[src]** |
| Admission/discharge/transfer/ICU | Verbatim codes | Role token + attributes (admission type in 3 categories, insurance, discharge location with facilities collapsed, ICU unit); transfers only admit/transfer **[src]** |
| Admission type quirk | — | Codes normalized before classification, so `EW EMER.` → OBSERVATION; only URGENT → EMERGENCY **[src]** (kept for fidelity) |
| DRG | HCFA and APR, one token each | HCFA number only + `DRG//UNKNOWN` after stays with none **[src]**; the missing-DRG look-ahead stays within the patient **[port]** |
| Death and discharge at the same time | Source order | Death before discharge **[src]** |
| Vocabulary | 11,958 tokens (7,379 value bins) | Fitted on train |

## Time

| Aspect | MEICAR | ETHOS |
|---|---|---|
| Gap tokens | `TIMELINE//DELTA//years//value_[…)` between timestamps, 23 bins (1 min – 40 y) | 19 interval tokens `5m-15m` … `=6mt` (repeated beyond six months); no token below 5 minutes **[src]** |
| Decoded time | Each delta bin's train-fitted mean gap (`value_mean`) | Each interval's train-fitted mean gap (ETHOS's interval estimates), clamped into the interval so it re-tokenizes identically **[port: the clamp]**; gaps under 5 minutes have no token and decode as zero. Same rule as MEICAR's |
| Record markers | `TIMELINE//START`, `TIMELINE//END` | `TIMELINE_END` **[src]** |

## Patient context

| MEICAR | ETHOS |
|---|---|
| Static data omitted (`static_inclusion_mode: OMIT`); birth is an ordinary event, usually outside the window | Fixed prefix per window: age (2 tokens), gender, marital status, race, BMI decile **[src]** |

## Model and training

| Aspect | MEICAR | ETHOS |
|---|---|---|
| Architecture | Llama (RoPE, RMSNorm, SwiGLU 4h, untied embeddings) | GPT-2 without biases (learned positions, LayerNorm, GELU 4h, tied embeddings) **[src]** |
| Size | h 64/128/192 × 4 layers, head dim 64 | The same **[cmp]** (ETHOS-ARES: 6 × 768) |
| Context | 512 (generation: prompt 384, rolling 256) | 512 for training and generation **[cmp]** (ETHOS-ARES: 2,048) |
| Windows | Per-patient 512-token windows | One stream of all patients, windows cross patient boundaries, first patient's context prefixed **[src]** |
| Optimizer | AdamW wd 0.01, clip 1, fp16 | AdamW (0.9, 0.95), wd 0.1 on matrices, clip 1, bf16 **[src]** |
| Schedule, batch | Cosine, 10% warmup, 64×512 tokens/step, LR swept | ETHOS cosine shape (2.5% warmup, min = peak/60), 64×512 tokens/step, small LR sweep, dropout 0 **[cmp]** |
| Selection | Tuning-shard loss | Loss on the last 0.5% of training tokens **[src]** |

## Generation and scoring

| Aspect | MEICAR | ETHOS |
|---|---|---|
| Prompt | Last 384 tokens up to the prediction time | Context + last timeline tokens up to the last event ≤ prediction time **[src]**/**[port]** |
| Stop | `TIMELINE//END` or 4,096 | `MEDS_DEATH`, `TIMELINE_END` or 4,096; no time limit **[port]** |
| Loop | Rolling chunks with KV cache (SGLang) | One full forward pass per token over the window **[src]** |
| Sampling | Temperature 1 | Temperature 1, per-(context, sample) seeds |
| Tokens → events | Codes; v0.5→v0.3 bin rank map | Invariant decoding to training source events; values re-binned to v0.3 bins **[port]** |
| Probability | Hits / futures resolving the window; task mean if none | Same (same scorer) |

## Task answerability (38 tasks)

| Target family | Tasks | ETHOS |
|---|---|---|
| ICU_DISCHARGE | T01–T04 | Answerable |
| MEDS_DEATH | T05, T06, T08, T17, T22, T27 | Answerable |
| LAB//RESULT value bins | T07, T09, T11–T16, T18–T20, T23, T26, T28 | Answerable if within ETHOS's top-200 labs (checked on full data) |
| MEDICATION//START | T10, T21, T24, T31, T35, T36 | Not answerable (dropped by ETHOS) |
| PROCEDURE//START | T25, T32, T33, T34, T38 | Not answerable (dropped by ETHOS) |
| INFUSION_START value bins | T29, T30, T37 | Not answerable (dropped by ETHOS) |

Unanswerable tasks are reported as (a) AUROC 0.5, (b) excluded with both models compared on the rest, and
(c) the mean AUROC over 100 random ETHOS vocabulary codes scored as if they were the target.
