"""Synthetic MEDS fixtures for the ETHOS tests (no real data).

``build_e2e_dataset`` extends core's signal dataset with what ETHOS's tokenization handles: static gender
(time null), birth (age tokens), a numeric lab (decile tokens) and hospital admission/discharge rows bound by
a predicates file (role tokens), plus a death for some subjects. Core's split canaries are added last.
"""

from __future__ import annotations

import random
from datetime import timedelta
from pathlib import Path

import polars as pl
from meds_algorithm.conformance.signal import add_split_canaries, build_signal_dataset

PREDICATES = """\
predicates:
  hospital_admission:
    code: {regex: "^ADMIT//"}
  hospital_discharge:
    code: {regex: "^DISCHARGE//"}
"""

TASK = """\
predicates:
  bg0:
    code: "BG//0"
trigger: _ANY_EVENT
windows:
  input:
    start: null
    end: trigger
    start_inclusive: true
    end_inclusive: true
    index_timestamp: end
  target:
    start: input.end
    end: start + 24h
    start_inclusive: false
    end_inclusive: true
    label: bg0
"""

# A small ETHOS that trains in seconds on CPU; deterministic (float32, no compile).
TINY = dict(
    n_positions=48, n_layer=1, n_head=2, n_embd=32, batch_size=16, gradient_accumulation_steps=1, max_iters=30,
    eval_interval=15, warmup_iters=5, lr_decay_iters=30, val_size=0.1, compile=False, dtype="float32",
    device="cpu", n_samples=3, max_new_tokens=24, learning_rate=1e-3, min_learning_rate=1e-4,
)


def _extend(shard: Path, rng: random.Random) -> None:
    events = pl.read_parquet(shard)
    rows = []
    for (subject_id,), frame in events.group_by(["subject_id"], maintain_order=True):
        start, end = frame["time"].min(), frame["time"].max()
        rows.append({"subject_id": subject_id, "time": None, "code": rng.choice(["GENDER//F", "GENDER//M"])})
        rows.append({"subject_id": subject_id, "time": start - timedelta(days=365 * rng.randint(20, 90)),
                     "code": "MEDS_BIRTH"})
        rows.append({"subject_id": subject_id, "time": start, "code": "ADMIT//EMERGENCY"})
        for _ in range(3):
            rows.append({"subject_id": subject_id, "time": start + timedelta(minutes=rng.randint(1, 50)),
                         "code": "LAB//CREATININE", "numeric_value": rng.uniform(0.4, 3.0)})
        rows.append({"subject_id": subject_id, "time": end, "code": "DISCHARGE//HOME"})
        if rng.random() < 0.2:
            rows.append({"subject_id": subject_id, "time": end, "code": "MEDS_DEATH"})
    extra = pl.DataFrame(rows, schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String,
                                       "numeric_value": pl.Float32})
    pl.concat([events, extra.select(events.columns).cast(events.schema)]).sort(
        "subject_id", "time", nulls_last=False, maintain_order=True
    ).write_parquet(shard)


def build_e2e_dataset(root: Path, *, seed: int = 0, n_train: int = 80) -> tuple[Path, Path, Path, Path, dict]:
    """Write the fixture; return (MEDS dir, labels dir, task criteria, predicates, canaries)."""
    meds = build_signal_dataset(Path(root) / "meds", n_train=n_train, n_tuning=12, n_held_out=12, seed=seed)
    rng = random.Random(seed)
    for split in ("train", "tuning", "held_out"):
        for shard in sorted((meds / "data" / split).glob("*.parquet")):
            _extend(shard, rng)
    canaries = add_split_canaries(meds)
    (Path(root) / "task.yaml").write_text(TASK)
    (Path(root) / "predicates.yaml").write_text(PREDICATES)
    return meds, meds / "task_labels" / "signal_task", Path(root) / "task.yaml", Path(root) / "predicates.yaml", canaries


OUTCOME_TASK = """\
predicates:
  outcome:
    code: "OUTCOME//EVENT"
trigger: _ANY_EVENT
windows:
  input:
    start: null
    end: trigger
    start_inclusive: true
    end_inclusive: true
    index_timestamp: end
  target:
    start: input.end
    end: start + 3h
    start_inclusive: false
    end_inclusive: true
    label: outcome
"""


def build_outcome_dataset(root: Path, *, shuffled: bool, seed: int = 0, n_train: int = 300,
                          n_held_out: int = 40) -> tuple[Path, Path, Path]:
    """Training: ``SIGNAL//POS`` is followed one hour later by ``OUTCOME//EVENT`` (``shuffled``: the outcome
    follows a random background code instead, at the same rate). Held out: half the histories end on the
    signal; the index is one hour after the last event. Returns (MEDS dir, index dir, task criteria)."""
    from datetime import datetime

    rng = random.Random(seed)
    background = [f"BG//{i}" for i in range(6)]
    base = datetime(2020, 1, 1)
    root = Path(root)
    splits, subject = {"train": n_train, "tuning": 10, "held_out": n_held_out}, 1
    assignments = []
    for split, n in splits.items():
        rows, index = [], []
        for k in range(n):
            start = base + timedelta(days=rng.randrange(200))
            codes = [rng.choice(background) for _ in range(rng.randint(6, 10))]
            if split == "held_out":
                positive = k % 2 == 0
                codes.append("SIGNAL//POS" if positive else rng.choice(background))
            else:
                for _ in range(2):
                    codes.insert(rng.randrange(len(codes) + 1), "SIGNAL//POS")
            timeline = []
            for code in codes:
                timeline.append(code)
                trigger = (code.startswith("BG//") and rng.random() < 2 / len(codes)) if shuffled else (
                    code == "SIGNAL//POS")
                if trigger and split != "held_out":
                    timeline.append("OUTCOME//EVENT")
            for offset, code in enumerate(timeline):
                rows.append({"subject_id": subject, "time": start + timedelta(hours=offset), "code": code})
            if split == "held_out":
                index.append({"subject_id": subject,
                              "prediction_time": start + timedelta(hours=len(timeline) - 1, minutes=1)})
            assignments.append({"subject_id": subject, "split": split})
            subject += 1
        (root / "meds" / "data" / split).mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows, schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String}).with_columns(
            pl.lit(None, dtype=pl.Float32).alias("numeric_value")
        ).write_parquet(root / "meds" / "data" / split / "0.parquet")
        if index:
            (root / "index").mkdir(parents=True, exist_ok=True)
            pl.DataFrame(index, schema={"subject_id": pl.Int64, "prediction_time": pl.Datetime("us")}).write_parquet(
                root / "index" / f"{split}.parquet"
            )
    (root / "meds" / "metadata").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(assignments, schema={"subject_id": pl.Int64, "split": pl.String}).write_parquet(
        root / "meds" / "metadata" / "subject_splits.parquet"
    )
    (root / "task.yaml").write_text(OUTCOME_TASK)
    return root / "meds", root / "index", root / "task.yaml"


MIMIC_LIKE_PREDICATES = """\
predicates:
  hospital_admission: {code: {regex: "^HOSPITAL_ADMISSION//.*"}}
  hospital_discharge: {code: {regex: "^HOSPITAL_DISCHARGE//.*"}}
  ED_registration: {code: {regex: "^ED_REGISTRATION//.*"}}
  ED_discharge: {code: {regex: "^ED_OUT//.*"}}
  icu_admission: {code: {regex: "^ICU_ADMISSION//.*"}}
  icu_discharge: {code: {regex: "^ICU_DISCHARGE//.*"}}
"""

_ICD10 = ["I10", "E119", "J9601", "N179", "K7030", "Z87891", "S0990XA"]
_ICD9 = ["4019", "25000", "5849", "486"]
_PCS10 = ["0BH17EZ", "02HV33Z", "5A1955Z"]
_PCS9 = ["9604", "3893"]
_DRUGS = ["acetaminophen", "furosemide", "heparin", "insulin", "metoprolol tartrate", "potassium chloride"]
_LABS = ["LAB//50912//mg/dL", "LAB//50983//mEq/L", "LAB//51222//g/dL", "LAB//51301//K/uL"]


def build_mimic_like_dataset(root: Path, *, seed: int = 0, n: tuple[int, int, int] = (60, 10, 10)) -> tuple[Path, Path]:
    """A synthetic dataset in MEDS-MIMIC's code formats (MIMIC_IV_MEDS ETL): no real data.

    Returns (MEDS dir, MEDS-DEV-style role predicates file).
    """
    from datetime import datetime

    rng = random.Random(seed)
    root = Path(root)
    subject, assignments = 1, []
    admission_types = ["EW EMER.", "URGENT", "ELECTIVE", "OBSERVATION ADMIT", "SURGICAL SAME DAY ADMISSION"]
    locations = ["HOME", "SKILLED NURSING FACILITY", "REHAB", "DIED", "HOME HEALTH CARE"]
    races = ["WHITE", "BLACK/AFRICAN AMERICAN", "UNKNOWN", "HISPANIC/LATINO - PUERTO RICAN", "ASIAN - CHINESE"]
    for split, count in zip(("train", "tuning", "held_out"), n, strict=True):
        rows = []
        for _ in range(count):
            t = datetime(2150, 1, 1) + timedelta(days=rng.randrange(3000))
            def add(code, when, value=None, text=None, subject=subject, rows=rows, **cols):
                rows.append({"subject_id": subject, "time": when, "code": code, "numeric_value": value,
                             "text_value": text, **cols})
            add(f"GENDER//{rng.choice('FM')}", None)
            add("MEDS_BIRTH", t - timedelta(days=365 * rng.randint(20, 90)))
            add("BMI (kg/m2)", t - timedelta(days=30), text=f"{rng.uniform(17, 40):.1f}")
            add("Blood Pressure", t - timedelta(days=30), text=f"{rng.randint(95, 170)}/{rng.randint(50, 100)}")
            race = rng.choice(races)
            for stay in range(rng.randint(1, 3)):
                adm = t + timedelta(days=stay * rng.randint(20, 200))
                dis = adm + timedelta(hours=rng.randint(30, 300))
                add(f"HOSPITAL_ADMISSION//{rng.choice(admission_types)}//EMERGENCY ROOM", adm,
                    insurance=rng.choice(["Medicare", "Medicaid", "Other"]),
                    marital_status=rng.choice(["MARRIED", "SINGLE", None]), race=race)
                add(f"TRANSFER_TO//{rng.choice(['admit', 'transfer', 'discharge'])}//Medicine", adm)
                for k in range(rng.randint(2, 6)):
                    when = adm + timedelta(hours=k * 6 + rng.randint(0, 5))
                    add(rng.choice(_LABS), when, value=rng.uniform(0.5, 150.0))
                    add(f"MEDICATION//{rng.choice(_DRUGS)}//Administered", when + timedelta(minutes=30))
                    add(f"MEDICATION//{rng.choice(_DRUGS)}//Not Given", when + timedelta(minutes=40))
                if rng.random() < 0.5:
                    icu = adm + timedelta(hours=10)
                    add("ICU_ADMISSION//Medical Intensive Care Unit (MICU)", icu)
                    add("ICU_DISCHARGE//Medical Intensive Care Unit (MICU)", icu + timedelta(hours=20))
                add("HCPCS//Hospital observation per hr", adm + timedelta(hours=2))
                proc = f"PROCEDURE//ICD//10//{rng.choice(_PCS10)}" if rng.random() < 0.6 else \
                    f"PROCEDURE//ICD//9//{rng.choice(_PCS9)}"
                add(proc, adm + timedelta(hours=12))
                for _ in range(rng.randint(1, 4)):
                    dx = f"DIAGNOSIS//ICD//10//{rng.choice(_ICD10)}" if rng.random() < 0.7 else \
                        f"DIAGNOSIS//ICD//9//{rng.choice(_ICD9)}"
                    add(dx, dis)
                if rng.random() < 0.7:
                    add(f"DRG//HCFA//{rng.choice(['0871', '291', '0193'])}//SEPTICEMIA", dis)
                if rng.random() < 0.5:
                    add("DRG//APR//720//SEPTICEMIA", dis)
                died = rng.random() < 0.15
                add(f"HOSPITAL_DISCHARGE//{'DIED' if died else rng.choice(locations)}", dis)
                if died:
                    add("MEDS_DEATH", dis)
                    break
            assignments.append({"subject_id": subject, "split": split})
            subject += 1
        frame = pl.DataFrame(rows, schema={
            "subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String, "numeric_value": pl.Float32,
            "text_value": pl.String, "insurance": pl.String, "marital_status": pl.String, "race": pl.String,
        }).sort("subject_id", "time", nulls_last=False, maintain_order=True)
        (root / "meds" / "data" / split).mkdir(parents=True, exist_ok=True)
        frame.write_parquet(root / "meds" / "data" / split / "0.parquet")
    (root / "meds" / "metadata").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(assignments, schema={"subject_id": pl.Int64, "split": pl.String}).write_parquet(
        root / "meds" / "metadata" / "subject_splits.parquet"
    )
    (root / "predicates.yaml").write_text(MIMIC_LIKE_PREDICATES)
    return root / "meds", root / "predicates.yaml"


def build_nwicu_like_dataset(root: Path, *, seed: int = 0, n: tuple[int, int, int] = (60, 10, 10)) -> Path:
    """A synthetic dataset in NWICU MEDS 0.0.13's code formats (taken from its codes.parquet; no real data)."""
    from datetime import datetime

    rng = random.Random(seed)
    root = Path(root)
    admissions = ["EMERGENCY//INTENSIVE CARE", "ELECTIVE//SURGERY", "URGENT//MEDICINE", "ELECTIVE-ROUTINE//UNK"]
    discharges = ["HOME OR SELF CARE", "EXPIRED", "SKILLED NURSING FACILITY OR SUBACUTE REHAB CARE",
                  "HOME WITH HOME HEALTH CARE", "INPATIENT HOSPICE"]
    labs = ["LAB//100001//mg/dL", "LAB//100002//mg/dL", "LAB//100006//%", "LAB//100004//mg/dL"]
    meds = ["ACETAMINOPHEN 325 MG ORAL TAB", "HEPARIN (PORCINE) 5,000 UNIT/ML INJECTION SOLN",
            "FUROSEMIDE 10 MG/ML INJECTION SOLN", "METOPROLOL TARTRATE 25 MG ORAL TAB", "BARIUM SULFATE 40 % SUSP"]
    subject, assignments = 1, []
    for split, count in zip(("train", "tuning", "held_out"), n, strict=True):
        rows = []
        for _ in range(count):
            t = datetime(2020, 1, 1) + timedelta(days=rng.randrange(2000))

            def add(code, when, value=None, subject=subject, rows=rows):
                rows.append({"subject_id": subject, "time": when, "code": code, "numeric_value": value})

            add(f"GENDER//{rng.choice('FMU')}", None)
            add("MEDS_BIRTH", t - timedelta(days=365 * rng.randint(20, 90)))
            for stay in range(rng.randint(1, 3)):
                adm = t + timedelta(days=stay * rng.randint(20, 200))
                dis = adm + timedelta(hours=rng.randint(30, 300))
                if rng.random() < 0.5:
                    add("ED_REGISTRATION", adm - timedelta(hours=3))
                    add("ED_OUT", adm - timedelta(hours=1))
                add(f"HOSPITAL_ADMISSION//{rng.choice(admissions)}", adm)
                add("ICU_ADMISSION//MICU", adm + timedelta(hours=2))
                for k in range(rng.randint(2, 6)):
                    when = adm + timedelta(hours=3 + k * 5)
                    add(rng.choice(labs), when, value=rng.uniform(0.5, 300.0))
                    add(f"MEDICATION//{rng.choice(meds)}//{rng.choice(['Confirmed', 'Applied', 'Not Given'])}",
                        when + timedelta(minutes=20))
                    add(f"PROCEDURE//START//{rng.choice(['700206', '701036'])}", when + timedelta(minutes=30))
                add("ICU_DISCHARGE//MICU", dis - timedelta(hours=4))
                for _ in range(rng.randint(1, 3)):
                    add(f"DIAGNOSIS//ICD//10//{rng.choice(_ICD10)}", dis)
                died = rng.random() < 0.15
                add(f"HOSPITAL_DISCHARGE//{'EXPIRED' if died else rng.choice(discharges)}", dis)
                if died:
                    add("MEDS_DEATH", dis)
                    break
            assignments.append({"subject_id": subject, "split": split})
            subject += 1
        frame = pl.DataFrame(rows, schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String,
                                           "numeric_value": pl.Float32}).sort(
            "subject_id", "time", nulls_last=False, maintain_order=True)
        (root / "meds" / "data" / split).mkdir(parents=True, exist_ok=True)
        frame.write_parquet(root / "meds" / "data" / split / "0.parquet")
    (root / "meds" / "metadata").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(assignments, schema={"subject_id": pl.Int64, "split": pl.String}).write_parquet(
        root / "meds" / "metadata" / "subject_splits.parquet")
    return root / "meds"
