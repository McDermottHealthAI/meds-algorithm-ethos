"""Label sampled futures with ACES, inside the isolated labeling environment (see pyproject.toml here).

Run by ethos_meds as ``python -I _aces_worker.py <work_dir>``. ``work_dir`` holds ``request.json`` (task
criteria and predicates paths), ``events.parquet`` (pseudo ``subject_id``, ``time``, ``code``,
``numeric_value``: each replicate's real history plus its decoded future), ``anchors.parquet`` (pseudo
``subject_id``, ``prediction_time``) and ``decode_table.parquet``. It writes ``labels.parquet`` (pseudo
``subject_id``, ``prediction_time``, ``determinable``, ``scored``, ``label``) and ``report.json``.

Labeling is MEDS-EIC-AR's (aces_to_meds_eic_ar.labeler.label_replicates) on the task's aces-relaxations
normal form, so ETHOS and MEDS-EIC-AR futures are read by the same code. The worker reads no labels.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import polars as pl
from aces.config import TaskExtractorConfig
from aces_relaxations import normalize
from aces_to_meds_eic_ar.labeler import label_replicates

CHUNK = 20_000


def ambiguity(cfg: TaskExtractorConfig, table: pl.DataFrame) -> dict:
    """Per plain predicate: token signatures whose training sources only partly match it.

    Decoding resamples a source per signature, so for these signatures the predicate's value on a decoded
    event is random with the training frequency; the ledger reports how many exist.
    """
    out = {}
    if table.is_empty():
        return out
    rows = table.select("signature", "code", pl.col("numeric_value").cast(pl.Float64))
    for name, predicate in cfg.plain_predicates.items():
        if predicate.static:
            continue
        frac = rows.with_columns(predicate.MEDS_eval_expr().cast(pl.Float64).alias("_m")).group_by("signature").agg(
            pl.col("_m").mean()
        )
        partial = frac.filter((pl.col("_m") > 0) & (pl.col("_m") < 1))
        if partial.height:
            out[name] = {
                "n_partial_signatures": partial.height,
                "examples": [
                    {"signature": list(s), "fraction": round(float(f), 4)}
                    for s, f in partial.sort("_m").head(5).iter_rows()
                ],
            }
    return out


def main(work: Path) -> None:
    request = json.loads((work / "request.json").read_text())
    try:
        cfg = TaskExtractorConfig.load(request["criteria_file"], request.get("predicates_file"))
        normalized = normalize(cfg)
    except Exception as error:  # noqa: BLE001 - reported back to the caller, which fails the command
        (work / "report.json").write_text(json.dumps({"error": f"{type(error).__name__}: {error}",
                                                      "traceback": traceback.format_exc()}))
        sys.exit(2)
    label_windows = [edge.name for edge in normalized.label_branch.edges]
    events = pl.read_parquet(work / "events.parquet")
    anchors = pl.read_parquet(work / "anchors.parquet").sort("subject_id")
    ids = anchors["subject_id"].to_list()
    parts = []
    for begin in range(0, len(ids), CHUNK):
        chunk = set(ids[begin : begin + CHUNK])
        a = anchors.filter(pl.col("subject_id").is_in(list(chunk)))
        e = events.filter(pl.col("subject_id").is_in(list(chunk)))
        parts.append(label_replicates(normalized, label_windows, e, a))
    labels = pl.concat(parts) if parts else anchors.head(0)
    labels.write_parquet(work / "labels.parquet")
    table = pl.read_parquet(work / "decode_table.parquet") if (work / "decode_table.parquet").exists() else pl.DataFrame()
    (work / "report.json").write_text(json.dumps({
        "label_windows": label_windows,
        "normalized_trigger": normalized.trigger.predicate,
        "decode_ambiguity": ambiguity(cfg, table),
    }))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
