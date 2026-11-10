"""``infer_trajectories`` payload (``ethos-trajectories/v1``): generated tokens, prompts and decoded MEDS events.

Files (each a directory of ``part-<n>.parquet`` files, one per chunk of index keys)::

    samples/   subject_id, prediction_time, sample, tokens (vocabulary ids), token_logprobs, stop_reason,
               prompt_last_event_time, decode diagnostics, retokenization_invariant, first_mismatch
    events/    subject_id, prediction_time, sample, time, code, numeric_value, text_value, (spec columns),
               token_start, token_stop: the decoded future of every sample
    prompts/   subject_id, prediction_time, context, timeline (vocabulary ids): each key's exact prompt
    vocab.json        the vocabulary (id order), so tokens can be read without the prepared data
    generation.json   settings, stop policy, model and data identities, totals

``prompts`` plus ``tokens`` determine every step's model input exactly (ETHOS's sliding window,
``n_positions``), and ``token_logprobs`` holds the sampled token's log probability, so a SCOPE rescoring
(``_scope.py``) can rebuild each context and check it recovers the sampler's distribution.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from ._decoding import DecodeTable, compare, retokenize
from ._generation import generate, key_seed  # noqa: F401 (key_seed seeds decoding)
from ._tokenizer import Tokenizer

PAYLOAD_FORMAT, PAYLOAD_VERSION = "ethos-trajectories", 1


def decode_samples(tokenizer: Tokenizer, table: DecodeTable, prompts: list[dict], samples: list[dict],
                   seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Decode every sample, re-tokenize the decoded events and compare them with the generated tokens."""
    itos = tokenizer.state.vocab
    last_event = {(p["subject_id"], p["prediction_time"]): p["last_event_us"] for p in prompts}
    events, anchors, rows = [], [], []
    for pseudo, sample in enumerate(samples):
        key = (sample["subject_id"], sample["prediction_time"])
        pt_us = int(np.datetime64(key[1], "us").astype(np.int64))
        start = last_event[key] if last_event[key] is not None else pt_us
        tokens = [itos[t] if t < len(itos) else f"<invalid:{t}>" for t in sample["tokens"]]
        rng = np.random.default_rng(key_seed(seed + 1, key[0], pt_us) + sample["sample"])
        decoded, diagnostics = table.decode(tokens, start, rng)
        for event in decoded:
            events.append({"_pseudo": pseudo, **event})
        anchors.append({"subject_id": pseudo, "time": start})
        rows.append({**sample, "prompt_last_event_time": start, **diagnostics, "_tokens": tokens})
    frame = pl.DataFrame(events, infer_schema_length=None) if events else pl.DataFrame(
        schema={"_pseudo": pl.Int64, "time": pl.Int64, "code": pl.String, "numeric_value": pl.Float64,
                "text_value": pl.String, "_token_start": pl.Int64, "_token_stop": pl.Int64})
    frame = frame.with_columns(pl.col("time").cast(pl.Datetime("us")))
    anchor_frame = pl.DataFrame(anchors).with_columns(pl.col("time").cast(pl.Datetime("us")))
    retokenized = retokenize(
        tokenizer, frame.rename({"_pseudo": "subject_id"}).drop("_token_start", "_token_stop"), anchor_frame
    )
    for pseudo, row in enumerate(rows):
        mismatch = compare(row.pop("_tokens"), row["stop_reason"], retokenized[pseudo])
        row["retokenization_invariant"] = mismatch is None
        row["first_mismatch"] = mismatch
    keys = pl.DataFrame([{"_pseudo": i, "subject_id": r["subject_id"], "prediction_time": r["prediction_time"],
                          "sample": r["sample"]} for i, r in enumerate(rows)])
    decoded_events = keys.join(frame, on="_pseudo", how="inner").drop("_pseudo").rename(
        {"_token_start": "token_start", "_token_stop": "token_stop"}
    )
    return pl.DataFrame(rows, infer_schema_length=None), decoded_events


def read(directory: Path, name: str, columns: list[str] | None = None) -> pl.DataFrame:
    """One of the payload's tables (``samples``, ``events`` or ``prompts``), all parts."""
    return pl.read_parquet(directory / name / "*.parquet", columns=columns)


def write_part(output: Path, part: int, prompts: list[dict], samples: pl.DataFrame, events: pl.DataFrame) -> dict:
    """Write one chunk's tables; return its totals for ``generation.json``."""
    for name in ("prompts", "samples", "events"):
        (output / name).mkdir(exist_ok=True)
    pl.DataFrame(prompts, infer_schema_length=None).with_columns(
        pl.col("prediction_time").cast(pl.Datetime("us"))
    ).drop("last_event_us").write_parquet(output / "prompts" / f"part-{part:05d}.parquet")
    samples = samples.rename({"logprobs": "token_logprobs"}).with_columns(
        pl.col("prediction_time").cast(pl.Datetime("us")),
        pl.col("prompt_last_event_time").cast(pl.Datetime("us")),
        pl.col("tokens").cast(pl.List(pl.UInt32)),
        pl.col("token_logprobs").cast(pl.List(pl.Float32)),
    )
    samples.write_parquet(output / "samples" / f"part-{part:05d}.parquet")
    events.with_columns(pl.col("prediction_time").cast(pl.Datetime("us"))).write_parquet(
        output / "events" / f"part-{part:05d}.parquet")
    counts = {
        "keys": len(prompts), "samples": samples.height,
        "generated_tokens": int(samples["tokens"].list.len().sum()), "decoded_events": events.height,
        "retokenization_invariant_samples": int(samples["retokenization_invariant"].sum()),
        "unmatched_tokens": int(samples["unmatched_tokens"].sum()),
        "synthesized_values": int(samples["synthesized_values"].sum()),
        "composed_codes": int(samples["composed_codes"].sum()),
        "irregular_interval_runs": int(samples["irregular_interval_runs"].sum()),
    }
    return {"counts": counts, "stop_reasons": dict(samples.group_by("stop_reason").len().iter_rows())}


def write_summary(output: Path, vocab: list[str], settings: dict, parts: list[dict]) -> None:
    totals: dict = {}
    for part in parts:
        for key, value in part["counts"].items():
            totals[key] = totals.get(key, 0) + value
        for reason, n in part["stop_reasons"].items():
            totals.setdefault("stop_reasons", {})
            totals["stop_reasons"][reason] = totals["stop_reasons"].get(reason, 0) + n
    (output / "vocab.json").write_text(json.dumps(vocab))
    (output / "generation.json").write_text(json.dumps({**settings, "totals": totals}, indent=2))


__all__ = ["DecodeTable", "PAYLOAD_FORMAT", "PAYLOAD_VERSION", "decode_samples", "generate", "read", "write_part",
           "write_summary"]
