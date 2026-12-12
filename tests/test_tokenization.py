"""ETHOS-ARES tokenization through this port's specs, on synthetic data in MEDS-MIMIC's code formats.

The MIMIC-IV spec (``package:mimic_iv``) must produce ETHOS-ARES's token families: role tokens with their
attributes, the DRG//UNKNOWN rule, ICD-9 -> ICD-10 and the ICD/ATC hierarchies, blood-pressure and decile
tokens, static attributes in the patient context, and death placed before a same-time discharge. Decoding must
be invariant: for real (tokenizer-produced) continuations, decode -> re-tokenize returns the same tokens, for
both the MIMIC and the generic spec.
"""

from __future__ import annotations

import pickle
from collections import Counter
from datetime import datetime, timedelta
from importlib.resources import files
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ethos_meds._decoding import DecodeTable, compare, retokenize
from ethos_meds._tokenizer import Tokenizer, read_meds_split
from ethos_meds.ethos_meds import create_repository

from .fixtures import build_e2e_dataset, build_mimic_like_dataset, build_nwicu_like_dataset

PROFILE = "zero_shot_materialized"
MIMIC_CONFIG = str(files("ethos_meds") / "_configs" / "mimic_iv.yaml")
NWICU_CONFIG = str(files("ethos_meds") / "_configs" / "nwicu.yaml")
NWICU_PREDICATES = str(files("ethos_meds") / "_specs" / "nwicu_predicates.yaml")


@pytest.fixture(scope="module")
def mimic(tmp_path_factory):
    root = tmp_path_factory.mktemp("mimic_like")
    meds, predicates = build_mimic_like_dataset(root)
    create_repository().run("preprocess_data", {
        "external_meds_dir": str(meds), "external_predicates_file": str(predicates),
        "output_data_dir": str(root / "data"), "config_file": MIMIC_CONFIG,
    }, profile=PROFILE)
    return meds, root / "data"


@pytest.fixture(scope="module")
def nwicu(tmp_path_factory):
    root = tmp_path_factory.mktemp("nwicu_like")
    meds = build_nwicu_like_dataset(root)
    create_repository().run("preprocess_data", {
        "external_meds_dir": str(meds), "external_predicates_file": NWICU_PREDICATES,
        "output_data_dir": str(root / "data"), "config_file": NWICU_CONFIG,
    }, profile=PROFILE)
    return meds, root / "data"


@pytest.fixture(scope="module")
def generic(tmp_path_factory):
    root = tmp_path_factory.mktemp("generic")
    meds, _, _, predicates, _ = build_e2e_dataset(root)
    create_repository().run("preprocess_data", {
        "external_meds_dir": str(meds), "external_predicates_file": str(predicates),
        "output_data_dir": str(root / "data"),
    }, profile=PROFILE)
    return meds, root / "data"


@pytest.fixture(scope="module")
def generic_mimic(tmp_path_factory):
    """MEDS-MIMIC-format data through the default (generic) spec: predicates are its only dataset input."""
    root = tmp_path_factory.mktemp("generic_mimic")
    meds, predicates = build_mimic_like_dataset(root)
    create_repository().run("preprocess_data", {
        "external_meds_dir": str(meds), "external_predicates_file": str(predicates),
        "output_data_dir": str(root / "data"),
    }, profile=PROFILE)
    return meds, root / "data"


def _timelines(meds: Path, data: Path, splits=("train", "tuning", "held_out")) -> tuple[Tokenizer, pl.DataFrame]:
    tokenizer = Tokenizer.load(data / "state")
    frames = [tokenizer.run_ops(tokenizer.prepare(pl.read_parquet(p), 0)) for s in splits for p in read_meds_split(meds, s)]
    return tokenizer, pl.concat([tokenizer.timeline(f) for f in frames])


def _tokenize(tokenizer: Tokenizer, rows: list[dict]) -> list[str]:
    frame = pl.DataFrame(rows, schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String,
                                       "numeric_value": pl.Float32, "text_value": pl.String,
                                       "insurance": pl.String, "marital_status": pl.String, "race": pl.String})
    return tokenizer.timeline(tokenizer.run_ops(tokenizer.prepare(frame, 0)))["code"].to_list()


def _row(code, hours=0, **values):
    return {"subject_id": 1, "time": datetime(2150, 1, 1) + timedelta(hours=hours), "code": code, **values}


def test_mimic_spec_produces_ethos_token_families(mimic):
    meds, data = mimic
    tokenizer, timeline = _timelines(meds, data, ("train",))
    codes = timeline["code"].to_list()
    for i, code in enumerate(codes):
        if code == "HOSPITAL_ADMISSION":
            assert codes[i + 1].startswith("ADMISSION_TYPE//") and codes[i + 2].startswith("INSURANCE//")
        if code == "HOSPITAL_DISCHARGE":
            assert codes[i + 1].startswith("DISCHARGE_LOCATION//")
        if code == "VITAL//BLOOD_PRESSURE":
            assert codes[i + 1][0] == "Q" and codes[i + 2][0] == "Q"
        if code.startswith("LAB//"):
            assert codes[i + 1] in {f"Q{k}" for k in range(1, 11)}, "every kept lab carries its decile"
    vocab = set(tokenizer.state.vocab)
    assert {"ADMISSION_TYPE//OBSERVATION", "ADMISSION_TYPE//EMERGENCY", "DRG//871", "DRG//UNKNOWN",
            "DISCHARGE_LOCATION//HEALTHCARE_FACILITY", "TRANSFER//MEDICINE", "ICU_ADMISSION",
            "ICU_TYPE//MEDICAL_INTENSIVE_CARE_UNIT_(MICU)", "ICU_DISCHARGE"} <= vocab
    assert not any(c.startswith(("DIAGNOSIS//", "PROCEDURE//", "MEDICATION//", "TRANSFER_TO//")) for c in vocab)
    assert not any("APR" in c for c in vocab), "ETHOS keeps only HCFA DRGs"


def test_mimic_spec_reproduces_ethos_rules(mimic):
    meds, data = mimic
    tokenizer = Tokenizer.load(data / "state")
    admission = dict(insurance="Medicare", marital_status="MARRIED", race="WHITE")
    # ETHOS unifies the admission code (removing '.') before its EMER. rule, so "EW EMER." is OBSERVATION;
    # only URGENT becomes EMERGENCY. This port reproduces that source behavior (IMPLEMENTATION_REPORT.md).
    assert "ADMISSION_TYPE//OBSERVATION" in _tokenize(tokenizer, [_row("HOSPITAL_ADMISSION//EW EMER.//ER", **admission)])
    assert "ADMISSION_TYPE//EMERGENCY" in _tokenize(tokenizer, [_row("HOSPITAL_ADMISSION//URGENT//ER", **admission)])
    # ICD-9 4019 is ICD-10 I10 (essential hypertension); ICD-10 E119 is chapter E11 + "9".
    tokens = _tokenize(tokenizer, [_row("DIAGNOSIS//ICD//9//4019", 1), _row("DIAGNOSIS//ICD//10//E119", 1),
                                   _row("HOSPITAL_DISCHARGE//HOME", 1)])
    assert tokens[:4] == ["ICD//CM//ESSENTIAL_(PRIMARY)_HYPERTENSION", "ICD//CM//TYPE_2_DIABETES_MELLITUS",
                          "ICD//CM//3-6//9", "DRG//UNKNOWN"], tokens
    tokens = _tokenize(tokenizer, [_row("HOSPITAL_DISCHARGE//DIED", 2), _row("MEDS_DEATH", 2)])
    assert tokens.index("MEDS_DEATH") < tokens.index("HOSPITAL_DISCHARGE"), "ETHOS puts death before discharge"
    tokens = _tokenize(tokenizer, [_row("MEDICATION//acetaminophen//Administered"),
                                   _row("MEDICATION//heparin//Not Given")])
    assert [t for t in tokens if t.startswith("ATC")] == [
        "ATC//N02//ANALGESICS", "ATC//4//B", "ATC//SFX//E01"], tokens
    tokens = _tokenize(tokenizer, [_row("PROCEDURE//ICD//10//0BH17EZ")])
    assert tokens[:7] == [f"ICD//PCS//{c}" for c in "0BH17EZ"]


def test_drg_unknown_does_not_depend_on_later_stays(mimic):
    """A stay's DRG//UNKNOWN is decided by its own rows, never by a later admission (deviation 4)."""
    meds, data = mimic
    tokenizer = Tokenizer.load(data / "state")
    first_stay = [_row("HOSPITAL_DISCHARGE//HOME", 1), _row("DIAGNOSIS//ICD//10//E119", 1)]
    later_stay = [_row("DIAGNOSIS//ICD//10//E119", 24 * 60), _row("HOSPITAL_DISCHARGE//HOME", 24 * 60)]
    alone = _tokenize(tokenizer, first_stay)
    with_later = _tokenize(tokenizer, first_stay + later_stay)
    assert alone[-1] == "DRG//UNKNOWN", alone  # the first stay's diagnoses end with no DRG
    assert with_later[: len(alone)] == alone, (alone, with_later)


def test_mimic_spec_prompts_are_future_blind(tmp_path):
    """Core's future perturbation must leave every ETHOS prompt unchanged under the MIMIC spec.

    The conformance suite's future-blind rerun goes through the generic spec only, which has neither
    MIMIC's admission-derived demographics nor its DRG rules. Here each held-out subject gets one key: half a
    day before their first admission (race, marital status and BMI only appear with later admissions), half
    at their first discharge (later stays follow). ``perturb_future`` deletes and rewrites everything after
    each key; the prompt (static context + timeline) at every key must be identical.
    """
    from meds_algorithm.conformance.temporal import perturb_future

    from ethos_meds._generation import PromptBuilder

    meds, predicates = build_mimic_like_dataset(tmp_path / "fixture", n=(60, 10, 40))
    held = pl.read_parquet(meds / "data" / "held_out" / "0.parquet")
    first = held.group_by("subject_id").agg(
        pl.col("time").filter(pl.col("code").str.starts_with("HOSPITAL_ADMISSION")).min().alias("admission"),
        pl.col("time").filter(pl.col("code").str.starts_with("HOSPITAL_DISCHARGE")).min().alias("discharge"),
    ).sort("subject_id").with_row_index("i")
    index = first.select(
        "subject_id",
        pl.when(pl.col("i") % 2 == 0).then(pl.col("admission") - pl.duration(hours=12))
        .otherwise(pl.col("discharge")).alias("prediction_time"),
        pl.when(pl.col("i") % 2 == 0).then(pl.lit("before first admission")).otherwise(pl.lit("at first discharge"))
        .alias("kind"),
    )
    (tmp_path / "index" / "held_out").mkdir(parents=True)
    index.select("subject_id", "prediction_time").write_parquet(tmp_path / "index" / "held_out" / "0.parquet")
    perturbed = perturb_future(meds, tmp_path / "index", tmp_path / "perturbed", splits=["held_out"], seed=1)

    def prompts(meds_dir: Path, name: str) -> dict:
        out = tmp_path / name
        create_repository().run("preprocess_data", {
            "external_meds_dir": str(meds_dir), "external_predicates_file": str(predicates),
            "output_data_dir": str(out), "config_file": MIMIC_CONFIG,
        }, profile=PROFILE)
        builder = PromptBuilder(out / "ethos" / "held_out", n_positions=2048)
        times = index["prediction_time"].cast(pl.Int64).to_list()
        return {s: builder.build(s, t) for s, t in zip(index["subject_id"].to_list(), times, strict=True)}

    original, rewritten = prompts(meds, "data_original"), prompts(perturbed, "data_perturbed")
    changed = [
        (kind, part)
        for s, kind in index.select("subject_id", "kind").iter_rows()
        for part in ("context", "timeline")
        if getattr(original[s], part) != getattr(rewritten[s], part)
    ]
    counts = dict(Counter(changed)) | {"keys": index.height}
    assert not changed, f"prompt parts changed by rewriting the future: {counts}"


def test_mimic_spec_patient_context(mimic):
    meds, data = mimic
    static = pickle.loads((data / "ethos" / "train" / "static_data.pickle").read_bytes())
    entry = next(iter(static.values()))
    assert list(entry) == ["BMI", "GENDER", "MARITAL", "MEDS_BIRTH", "RACE"], "ETHOS's static prefixes, sorted"
    races = {c for e in static.values() for c in e["RACE"]["code"]}
    assert races <= {"RACE//WHITE", "RACE//BLACK", "RACE//UNKNOWN", "RACE//HISPANIC", "RACE//ASIAN"}
    assert all(len(e["RACE"]["code"]) == 1 for e in static.values()), "ETHOS keeps one race per subject"
    assert {c.split("//")[1][0] for e in static.values() for c in e["BMI"]["code"] if "UNKNOWN" not in c} == {"Q"}


def test_nwicu_spec_produces_ethos_token_families(nwicu):
    meds, data = nwicu
    tokenizer, timeline = _timelines(meds, data, ("train",))
    vocab = set(tokenizer.state.vocab)
    assert {"HOSPITAL_ADMISSION", "ADMISSION_TYPE//EMERGENCY", "ADMISSION_TYPE//SCHEDULED", "HOSPITAL_DISCHARGE",
            "DISCHARGE_LOCATION//DIED", "DISCHARGE_LOCATION//HOME", "DISCHARGE_LOCATION//HEALTHCARE_FACILITY",
            "ICU_ADMISSION", "ICU_TYPE//MICU", "ICU_DISCHARGE", "ED_REGISTRATION", "ED_OUT", "MEDS_DEATH",
            "ATC//N02//ANALGESICS"} <= vocab
    assert not any(c.startswith(("MEDICATION//", "PROCEDURE//", "DIAGNOSIS//", "DRG")) for c in vocab)
    codes = timeline["code"].to_list()
    assert all(codes[i + 1][0] == "Q" for i, c in enumerate(codes) if c.startswith("LAB//"))


def test_statistics_are_fitted_on_train_only(generic):
    meds, data = generic
    tokenizer = Tokenizer.load(data / "state")
    held_out_only = {"CANARY//held_out", "CANARY//tuning"}
    assert not held_out_only & set(tokenizer.state.vocab)
    assert not held_out_only & set(tokenizer.state.counts or {})
    table = pl.read_parquet(data / "state" / "decode_table.parquet")
    assert not held_out_only & set(table["code"].to_list()), "decoding sources come from training rows only"


def test_generic_spec_keeps_role_details_and_splits_codes(generic_mimic):
    """Role tokens keep the rest of their code; every multi-segment code becomes per-segment tokens."""
    meds, data = generic_mimic
    tokenizer, timeline = _timelines(meds, data, ("train",))
    codes = timeline["code"].to_list()
    assert {"HOSPITAL_ADMISSION//URGENT", "HOSPITAL_ADMISSION//EMERGENCY_ROOM", "HOSPITAL_DISCHARGE//DIED",
            "LAB//50912", "LAB//MG/DL", "MEDICATION//ADMINISTERED"} <= set(tokenizer.state.vocab)
    assert not [c for c in codes if c.count("//") > 1], "a timeline token kept more than one separator"
    follows = Counter(b for a, b in zip(codes, codes[1:]) if a == "HOSPITAL_ADMISSION")
    assert set(follows) <= {t for t in tokenizer.state.vocab if t.startswith("HOSPITAL_ADMISSION//")}
    assert sum(follows.values()) == codes.count("HOSPITAL_ADMISSION") > 0
    assert _tokenize(tokenizer, [_row("LAB//50912//mg/dL", numeric_value=1.0)])[:2] == ["LAB//50912", "LAB//MG/DL"]


def test_generic_spec_keeps_only_the_most_frequent_numeric_codes(tmp_path):
    """``top_numeric`` keeps the N numeric codes most frequent in train and drops the others' events whole."""
    meds, predicates = build_mimic_like_dataset(tmp_path / "fixture")
    spec = (files("ethos_meds") / "_specs" / "generic.yaml").read_text().replace("top_n: 200", "top_n: 2")
    (tmp_path / "spec.yaml").write_text(spec)
    (tmp_path / "config.yaml").write_text(f"tokenization_file: {(tmp_path / 'spec.yaml').as_posix()}\n")
    create_repository().run("preprocess_data", {
        "external_meds_dir": str(meds), "external_predicates_file": str(predicates),
        "output_data_dir": str(tmp_path / "data"), "config_file": str(tmp_path / "config.yaml"),
    }, profile=PROFILE)
    tokenizer = Tokenizer.load(tmp_path / "data" / "state")
    numeric = Counter()
    for path in read_meds_split(meds, "train"):
        rows = pl.read_parquet(path).filter(pl.col("numeric_value").is_not_null() & pl.col("time").is_not_null())
        numeric.update(rows["code"].to_list())
    top, rest = [c for c, _ in numeric.most_common()][:2], [c for c, _ in numeric.most_common()][2:]
    assert rest, "the fixture must have more numeric codes than the cap"
    labs = {t for t in tokenizer.state.vocab if t.startswith("LAB//")}
    expected = {"LAB//" + part.upper() for c in top if c.startswith("LAB//") for part in c.split("//")[1:]}
    assert labs == expected, (labs, top)
    assert set(tokenizer.state.quantiles) == {"QUANTILE//" + c.upper().replace(" ", "_") for c in top}


def _invariance(meds: Path, data: Path) -> tuple[int, int, int]:
    tokenizer, timeline = _timelines(meds, data)
    table = DecodeTable.from_frame(pl.read_parquet(data / "state" / "decode_table.parquet"),
                                   tokenizer.state.interval_estimates["mean"], tokenizer.state.quantiles,
                                   tokenizer.spec.ops, tokenizer.state.vocab)
    rng = np.random.default_rng(0)
    cases, events, anchors = [], [], []
    for _, frame in timeline.group_by(["subject_id"], maintain_order=True):
        codes = frame["code"].to_list()
        times = frame["time"].cast(pl.Int64).to_list()
        for fraction in (0.2, 0.5, 0.8):
            cut = max(1, int(len(codes) * fraction))
            while cut < len(codes) - 1 and times[cut] == times[cut - 1]:
                cut += 1  # cut between event times, as a prompt ends at a time boundary
            while cut > 1 and codes[cut - 1] in table.means:
                cut -= 1
            pseudo = len(cases)
            decoded, _ = table.decode(codes[cut:], times[cut - 1], rng)
            events += [{"subject_id": pseudo, **e} for e in decoded]
            anchors.append({"subject_id": pseudo, "time": times[cut - 1]})
            cases.append(codes[cut:])
    frame = pl.DataFrame(events, infer_schema_length=None).with_columns(pl.col("time").cast(pl.Datetime("us")))
    retokenized = retokenize(tokenizer, frame.drop("_token_start", "_token_stop"),
                             pl.DataFrame(anchors).with_columns(pl.col("time").cast(pl.Datetime("us"))))
    same = sum(compare(c, "TIMELINE_END", retokenized[i]) is None for i, c in enumerate(cases))
    return same, len(cases), sum(map(len, cases))


@pytest.mark.parametrize("spec", ["mimic", "nwicu", "generic", "generic_mimic"])
def test_decoding_is_invariant_on_tokenizer_output(spec, request):
    meds, data = request.getfixturevalue(spec)
    same, total, tokens = _invariance(meds, data)
    assert tokens > 1000 and same == total, f"{total - same} of {total} continuations changed on re-tokenization"
