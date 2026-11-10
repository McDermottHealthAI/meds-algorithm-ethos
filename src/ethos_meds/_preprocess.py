"""``preprocess_data``: tokenize a MEDS dataset the ETHOS-ARES way, fitting only on ``train``.

Shard by shard, so memory is bounded by one shard per worker (ETHOS-ARES likewise processes shards
independently and reduces statistics with its ``agg`` steps). Fitting runs the spec's ops in segments split at
its fit points, writing each segment's per-shard output to a work directory and reducing that segment's
statistic (code counts, decile breaks) before the next starts; then static prefixes, interval estimates and the
vocabulary are fitted on the final training frames. Every other split is transformed with the frozen state.

Payload (``ethos-tokenized/v1``)::

    ethos/<split>/          ETHOS-ARES tokenized dataset (read by ETHOS's TimelineDataset)
    state/tokenizer.json    fitted tokenizer state, spec and predicates (for re-tokenizing decoded events)
    state/decode_table.parquet  signature -> training source rows (see _decoding.py)
    splits.json             subjects per split, shard provenance, fitted-population identity
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import shutil
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from ._decoding import decode_table_part, finalize_decode_table
from ._ops import QUANTILE_MARKER
from ._tokenizer import SPLITS, Tokenizer, load_tokenization, read_meds_split, write_split_metadata

PAYLOAD_FORMAT, PAYLOAD_VERSION = "ethos-tokenized", 1


def _subjects(meds_dir: Path, split: str, shards: list[Path]) -> list[int]:
    splits_file = meds_dir / "metadata" / "subject_splits.parquet"
    if splits_file.is_file():
        frame = pl.read_parquet(splits_file)
        return sorted(frame.filter(pl.col("split") == split)["subject_id"].cast(pl.Int64).to_list())
    return sorted({s for p in shards for s in pl.read_parquet(p, columns=["subject_id"])["subject_id"].to_list()})


def _map(function: Callable, items: Iterable, workers: int) -> list:
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [function(*item) for item in items]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(function, *zip(*items, strict=True)))


# ---- per-shard work (top-level functions so worker processes can run them) -----------------------------


def _segment(tokenizer: Tokenizer, source: Path, offset: int, previous: Path | None, before: str | None,
             ops: list, fit_op: str | None, out: Path, stats: Path):
    frame = tokenizer.prepare(pl.read_parquet(source), offset) if previous is None else pl.read_parquet(previous)
    if before == "fit_quantiles":
        frame = tokenizer._apply(frame, {"op": "fit_quantiles"})
    frame = tokenizer.apply_segment(frame, ops)
    frame.write_parquet(out)
    if fit_op == "fit_counts":
        return Tokenizer.shard_counts(frame)
    if fit_op == "fit_quantiles":
        return Tokenizer.shard_quantile_values(frame, stats)
    if frame.filter(pl.col("code").str.starts_with(QUANTILE_MARKER)).height:
        raise ValueError("Quantile markers remain after the ops; the spec needs a fit_quantiles op after them")
    return None


def _train_summary(tokenizer: Tokenizer, final: Path, intervals: Path):
    frame = pl.read_parquet(final)
    timeline = tokenizer.timeline(frame)
    return (tokenizer.static_prefixes_of(frame), tokenizer.static_codes_of(frame),
            Tokenizer.shard_counts(timeline), Tokenizer.shard_intervals(timeline, intervals))


def _write_shard(tokenizer: Tokenizer, source: Path, offset: int, final: Path | None, out: Path, k: int):
    """Tensorize one shard (transforming it first unless it is a fitted training shard); static data and,
    for training shards, the decoding-table part."""
    from ._timeline import tensorize

    raw = tokenizer.prepare(pl.read_parquet(source), offset)
    frame = pl.read_parquet(final) if final is not None else tokenizer.run_ops(raw)
    from ethos.vocabulary import Vocabulary

    tensorize(tokenizer.timeline(frame), out, Vocabulary(tokenizer.state.vocab))
    static = tokenizer.static_data(frame, frame["subject_id"].unique().to_list())
    part = decode_table_part(tokenizer, raw, frame, k) if final is not None else None
    return static, part


def preprocess(meds_dir: Path, predicates_file: Path | None, tokenization_file: Path | None,
               num_quantiles: int, sources_per_signature: int, output: Path, workers: int = 1) -> None:
    spec, predicates = load_tokenization(tokenization_file, predicates_file)
    tokenizer = Tokenizer(spec, predicates, num_quantiles)
    shards = {split: read_meds_split(meds_dir, split) for split in SPLITS}
    if not shards["train"]:
        raise FileNotFoundError(f"{meds_dir} has no data/train/*.parquet shards to fit the tokenizer on")
    offsets, offset = {}, 0  # source ids: globally unique row numbers, from file metadata
    for split in SPLITS:
        for path in shards[split]:
            offsets[path] = offset
            offset += pq.ParquetFile(path).metadata.num_rows
    work = output / "_work"
    train = shards["train"]

    # Fit: the spec's segments, each followed by its statistic's reduction.
    previous, before = [None] * len(train), None
    for number, (ops, fit_op) in enumerate(tokenizer._segments()):
        directory = work / f"segment{number}"
        directory.mkdir(parents=True)
        outs = [directory / f"{i}.parquet" for i in range(len(train))]
        stats = [directory / f"{i}.stats.parquet" for i in range(len(train))]
        results = _map(_segment, [(tokenizer, s, offsets[s], p, before, ops, fit_op, o, q)
                                  for s, p, o, q in zip(train, previous, outs, stats, strict=True)], workers)
        if fit_op == "fit_counts":
            tokenizer.state.counts = Tokenizer.reduce_counts(results)
        elif fit_op == "fit_quantiles":
            tokenizer.fit_quantiles(results, directory)
        previous, before = outs, fit_op
    finals = previous

    summaries = _map(_train_summary, [(tokenizer, f, work / f"intervals{i}.parquet") for i, f in enumerate(finals)],
                     workers)
    tokenizer.state.static_prefixes = sorted(set().union(*(s[0] for s in summaries)))
    tokenizer.fit_intervals([s[3] for s in summaries], work)
    tokenizer.fit_vocab(set().union(*(s[1] for s in summaries)), Tokenizer.reduce_counts(s[2] for s in summaries))
    tokenizer.save(output / "state")

    provenance = {"population": {"fitted_on": "train"}, "splits": {}}
    for split in SPLITS:
        subjects = _subjects(meds_dir, split, shards[split])
        provenance["splits"][split] = {"subjects": subjects,
                                       "shards": [str(p.relative_to(meds_dir)) for p in shards[split]]}
        if not shards[split]:
            continue
        directory = output / "ethos" / split
        directory.mkdir(parents=True)
        items = [(tokenizer, s, offsets[s], finals[i] if split == "train" else None, directory / f"{i}.safetensors",
                  sources_per_signature) for i, s in enumerate(shards[split])]
        results = _map(_write_shard, items, workers)
        static = {}
        for shard_static, _ in results:
            static.update(shard_static)
        missing = [s for s in subjects if s not in static]  # subjects whose every event was filtered
        if missing:
            static.update(tokenizer.static_data(pl.DataFrame(schema={"subject_id": pl.Int64, "time": pl.Datetime("us"),
                                                                     "code": pl.String}), missing))
        write_split_metadata(tokenizer, static, directory)
        if split == "train":
            table = finalize_decode_table([part for _, part in results], sources_per_signature)
            table.write_parquet(output / "state" / "decode_table.parquet")
    digest = hashlib.sha256(json.dumps(provenance["splits"]["train"]["subjects"]).encode()).hexdigest()
    provenance["population"]["train_subjects_digest"] = f"sha256:{digest}"
    (output / "splits.json").write_text(json.dumps(provenance))
    shutil.rmtree(work)
