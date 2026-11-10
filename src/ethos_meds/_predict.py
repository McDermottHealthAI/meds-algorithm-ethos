"""``predict_zero_shot_materialized``: label every sampled future with ACES and average per key.

Each (key, sample) becomes one pseudo subject whose events are the key's real MEDS history up to its
prediction time plus that sample's decoded future. MEDS-EIC-AR's labeler (``label_replicates`` on the task's
aces-relaxations normal form) runs in the isolated environment and reports, per replicate, whether the label
window resolved (*determinable*), whether every criterion also held (*scored*) and the label. A key's
probability is the fraction of its scored samples with a positive label, ``P(label | criteria hold)`` under
ETHOS; a key with no scored sample gets 0.5 and is listed in ``abstentions.csv`` (declared policy; MEDS-EIC-AR
abstains with null, which MEDS predictions do not allow).

Payload (``ethos-predictions/v1``): ``predictions.parquet``, ``relaxations.yaml``, ``labeling.json``,
``abstentions.csv``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import polars as pl

from meds_algorithm import RelaxationLedger

from ._aces import label, lock_digest
from ._tokenizer import read_meds_split

PAYLOAD_FORMAT, PAYLOAD_VERSION = "ethos-predictions", 1
ABSTAIN_PROBABILITY = 0.5
KEYS = ["subject_id", "prediction_time"]


def histories(meds_dir: Path, index: pl.DataFrame) -> pl.DataFrame:
    """Each key's real MEDS events at or before its prediction time (plus static rows), from every split."""
    subjects = index["subject_id"].unique().to_list()
    parts = []
    for split in sorted(index["split"].unique().to_list()):
        for path in read_meds_split(meds_dir, split):
            frame = pl.read_parquet(path)
            if "numeric_value" not in frame.columns:
                frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("numeric_value"))
            parts.append(frame.select(
                pl.col("subject_id").cast(pl.Int64), pl.col("time").cast(pl.Datetime("us")),
                pl.col("code").cast(pl.String), pl.col("numeric_value").cast(pl.Float64),
            ).filter(pl.col("subject_id").is_in(subjects)))
    events = pl.concat(parts)
    keyed = index.select(KEYS).join(events, on="subject_id", how="inner")
    return keyed.filter(pl.col("time").is_null() | (pl.col("time") <= pl.col("prediction_time")))


def predict(meds_dir: Path, index: pl.DataFrame, trajectories: Path, prepared: Path, criteria: Path,
            predicates: Path | None, output: Path) -> None:
    samples = pl.read_parquet(trajectories / "samples.parquet", columns=[*KEYS, "sample", "stop_reason",
                                                                        "retokenization_invariant"])
    future = pl.read_parquet(trajectories / "events.parquet", columns=[*KEYS, "sample", "time", "code",
                                                                      "numeric_value"])
    replicates = samples.select(*KEYS, "sample").with_row_index("pseudo").with_columns(pl.col("pseudo").cast(pl.Int64))
    history = histories(meds_dir, index)
    events = pl.concat([
        replicates.join(history, on=KEYS, how="inner").select("pseudo", "time", "code", "numeric_value"),
        replicates.join(future, on=[*KEYS, "sample"], how="inner").select(
            "pseudo", "time", "code", pl.col("numeric_value").cast(pl.Float64)
        ),
    ]).rename({"pseudo": "subject_id"})
    pre_index = replicates.join(future, on=[*KEYS, "sample"], how="inner").filter(
        pl.col("time") <= pl.col("prediction_time")
    ).height
    anchors = replicates.select(pl.col("pseudo").alias("subject_id"), "prediction_time")

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        events.sort("subject_id", "time", nulls_last=False).write_parquet(work / "events.parquet")
        anchors.write_parquet(work / "anchors.parquet")
        pl.read_parquet(prepared / "state" / "decode_table.parquet", columns=["signature", "code", "numeric_value"]) \
            .write_parquet(work / "decode_table.parquet")
        (work / "request.json").write_text(json.dumps({
            "criteria_file": str(Path(criteria).resolve()),
            "predicates_file": None if predicates is None else str(Path(predicates).resolve()),
        }))
        report = label(work)
        labels = pl.read_parquet(work / "labels.parquet")

    per_sample = replicates.join(labels.rename({"subject_id": "pseudo"}).drop("prediction_time"), on="pseudo",
                                 how="left").with_columns(pl.col("determinable", "scored").fill_null(False))
    per_key = per_sample.group_by(KEYS).agg(
        pl.len().alias("n_samples"),
        pl.col("determinable").sum().alias("n_determinable"),
        pl.col("scored").sum().alias("n_scored"),
        (pl.col("scored") & pl.col("label").fill_null(False)).sum().alias("n_positive"),
    )
    predictions = index.select(KEYS).join(per_key, on=KEYS, how="left").with_columns(
        pl.when(pl.col("n_scored") > 0).then(pl.col("n_positive") / pl.col("n_scored"))
        .otherwise(pl.lit(ABSTAIN_PROBABILITY)).cast(pl.Float64).alias("predicted_boolean_probability")
    ).with_columns((pl.col("predicted_boolean_probability") > 0.5).alias("predicted_boolean_value"))
    predictions.select(*KEYS, "predicted_boolean_value", "predicted_boolean_probability").write_parquet(
        output / "predictions.parquet"
    )
    abstained = predictions.filter(pl.col("n_scored").fill_null(0) == 0).select(KEYS)
    abstained.write_csv(output / "abstentions.csv")

    n = per_sample.height
    counts = {
        "keys": predictions.height,
        "samples": n,
        "determinable": int(per_sample["determinable"].sum()),
        "scored": int(per_sample["scored"].sum()),
        "rejected_by_criteria": int((per_sample["determinable"] & ~per_sample["scored"]).sum()),
        "undeterminable": int((~per_sample["determinable"]).sum()),
        "abstained_keys": abstained.height,
        "non_invariant_samples": int((~samples["retokenization_invariant"]).sum()),
        "decoded_events_at_or_before_prediction_time": pre_index,
        "stop_reasons": dict(samples.group_by("stop_reason").len().iter_rows()),
    }
    steps = [
        {"name": "normalize", "kind": "label_preserving", "direction": "exact",
         "detail": "aces-relaxations normal form re-rooted at the prediction time; labeled with MEDS-EIC-AR's "
                   f"label_replicates (label windows {report.get('label_windows')})"},
        {"name": "monte_carlo", "kind": "approximation", "direction": "unbiased",
         "detail": f"{n} ETHOS futures over {predictions.height} keys; probability = positive / scored samples"},
        {"name": "criteria_conditioning", "kind": "algorithm_assumption", "direction": "unknown",
         "detail": f"{counts['rejected_by_criteria']} samples violated a criterion and were dropped: the estimate "
                   "is P(label | criteria hold on the future)"},
        {"name": "unresolved_futures", "kind": "approximation", "direction": "unknown",
         "detail": f"{counts['undeterminable']} samples ended (death, TIMELINE_END, budget) before the label "
                   f"window resolved and were dropped; stop reasons {counts['stop_reasons']}"},
        {"name": "abstention", "kind": "algorithm_assumption", "direction": "unknown",
         "detail": f"{abstained.height} keys had no scored sample and were assigned {ABSTAIN_PROBABILITY} "
                   "(abstentions.csv)"},
        {"name": "pre_index_events", "kind": "algorithm_assumption", "direction": "unknown",
         "detail": f"{pre_index} decoded events fall at or before their prediction time (generation starts at the "
                   "last real event, as in ETHOS and MEDS-EIC-AR); the normal form only reads after it"},
        {"name": "decoding", "kind": "algorithm_assumption", "direction": "unknown",
         "detail": f"{counts['non_invariant_samples']} samples do not re-tokenize to their tokens; predicates "
                   f"partly matched by a token signature's training sources: "
                   f"{ {k: v['n_partial_signatures'] for k, v in report.get('decode_ambiguity', {}).items()} }"},
    ]
    RelaxationLedger(
        query_language="ACES evaluated on real MEDS history plus ETHOS-sampled futures decoded to MEDS events",
        decoded_quantity="Mean over sampled futures whose label window resolves and whose criteria hold of the "
                         "ACES label (P(label | criteria) under ETHOS); 0.5 where no future qualifies",
        exact=False,
        steps=steps,
    ).write(output)
    (output / "labeling.json").write_text(json.dumps({
        "counts": counts, "report": report, "labeling_environment_lock": lock_digest(),
        "abstain_probability": ABSTAIN_PROBABILITY,
    }, indent=2, default=str))
