"""ETHOS-ARES tokenization of any MEDS dataset: fit on the training split, apply frozen to every split.

The pipeline mirrors ETHOS-ARES's ``run_tokenization`` stage list (``configs/dataset/mimic.yaml``): the spec's
ops (``_ops.py``) in order, with ``fit_counts`` (ETHOS ``CodeCounter``) and ``fit_quantiles`` (ETHOS
``Quantizator`` + ``transform_to_quantiles``) where the spec places them, then ETHOS's fixed tail: collect
static attributes into the patient context and remove them from the timeline, inject ETHOS's time-interval
tokens and ``TIMELINE_END``, estimate interval durations and count codes for the vocabulary.

Every statistic (code counts, top-N selections, decile breaks, interval estimates, vocabulary, static
attribute prefixes, the decoding table) is fitted on ``train`` alone and frozen before ``tuning`` and
``held_out`` are transformed (contract section 2.1). ETHOS-ARES fits on its own training split the same way.
"""

from __future__ import annotations

import json
import pickle
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from importlib.resources import files
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from ethos.constants import SpecialToken as ST
from ethos.tokenize.common import IntervalEstimator, Quantizator, inject_time_intervals, transform_to_quantiles
from ethos.vocabulary import Vocabulary

from ._ops import FIT_OPS, OPS, PRIMARY, QUANTILE_MARKER, RAW_CODE, SRC, OpContext
from ._predicates import load_predicates

# ETHOS-ARES configs/tokenization.yaml: label -> lower bound of the gap since the previous event.
TIME_INTERVALS_SPEC: dict[str, dict[str, int]] = {
    "5m-15m": {"minutes": 5},
    "15m-45m": {"minutes": 15},
    "45m-1h15m": {"minutes": 45},
    "1h15m-2h": {"hours": 1, "minutes": 15},
    "2h-3h": {"hours": 2},
    "3h-5h": {"hours": 3},
    "5h-8h": {"hours": 5},
    "8h-12h": {"hours": 8},
    "12h-18h": {"hours": 12},
    "18h-1d": {"hours": 18},
    "1d-2d": {"days": 1},
    "2d-4d": {"days": 2},
    "4d-7d": {"days": 4},
    "7d-12d": {"days": 7},
    "12d-20d": {"days": 12},
    "20d-30d": {"days": 20},
    "30d-2mt": {"days": 30},
    "2mt-6mt": {"days": 60},
    "=6mt": {"days": 180},
}
INTERVAL_LOWER_US = {k: int(timedelta(**v) / timedelta(microseconds=1)) for k, v in TIME_INTERVALS_SPEC.items()}
NON_EVENT_TOKENS = frozenset(INTERVAL_LOWER_US) | {str(ST.TIMELINE_END)}
BIRTH, UNKNOWN_BIRTH = str(ST.DOB), f"{ST.DOB}//UNKNOWN"
SPLITS = ("train", "tuning", "held_out")
BASE_COLUMNS = ("subject_id", "time", "code", "numeric_value", "text_value")
SPECS_DIR = files("ethos_meds") / "_specs"


def static_prefix(code: pl.Expr) -> pl.Expr:
    """ETHOS groups static tokens by the code text before the first ``//``."""
    return code.str.split("//").list.first()


@dataclass(frozen=True)
class TokenizationSpec:
    """The ordered ops plus the attribute prefixes that belong in the patient context, not the timeline."""

    ops: tuple[Mapping[str, Any], ...]
    static_attributes: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()

    @classmethod
    def load(cls, path: Path | None) -> TokenizationSpec:
        path = Path(SPECS_DIR / "generic.yaml") if path is None else Path(path)
        document = yaml.safe_load(path.read_text())
        ops = []
        for entry in document.get("ops", []):
            entry = {"op": entry} if isinstance(entry, str) else dict(entry)
            if entry["op"] not in OPS and entry["op"] not in FIT_OPS:
                raise ValueError(f"Unknown tokenization op {entry['op']!r} in {path}")
            ops.append(entry)
        unknown = set(document) - {"ops", "static_attributes", "columns", "description"}
        if unknown:
            raise ValueError(f"Unknown tokenization spec keys {sorted(unknown)} in {path}")
        return cls(
            ops=tuple(ops),
            static_attributes=tuple(document.get("static_attributes", ())),
            columns=tuple(document.get("columns", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"ops": [dict(op) for op in self.ops], "static_attributes": list(self.static_attributes),
                "columns": list(self.columns)}


@dataclass
class FittedState:
    """Everything fitted on the training split; persisted as ``state/`` in the prepared-data artifact."""

    counts: dict[str, int] | None = None  # after fit_counts (ordered by count desc, code asc)
    quantiles: dict[str, list[float]] | None = None  # decile breaks per quantile marker
    static_prefixes: list[str] = field(default_factory=list)
    vocab: list[str] | None = None
    interval_estimates: dict[str, dict[str, float]] | None = None


def _ordered_counts(frames: Iterable[pl.DataFrame]) -> dict[str, int]:
    """ETHOS ``CodeCounter`` over all shards; ties broken by code so the order (and top-N) is deterministic."""
    parts = [f.select(pl.col("code").value_counts()).unnest("code") for f in frames]
    if not parts:
        return {}
    total = pl.concat(parts).group_by("code").agg(pl.col("count").sum()).sort(
        ["count", "code"], descending=[True, False]
    )
    return dict(zip(total["code"].to_list(), total["count"].to_list(), strict=True))


class Tokenizer:
    """Applies a spec with frozen state. Construct, ``fit`` on train shards, then ``transform`` any shard."""

    def __init__(self, spec: TokenizationSpec, predicates: Mapping[str, Any], num_quantiles: int,
                 state: FittedState | None = None):
        self.spec = spec
        self.predicates = predicates
        self.num_quantiles = num_quantiles
        self.state = state or FittedState()
        for op in spec.ops:  # Fail before any work on a spec that names an undefined predicate.
            for name in [op.get("predicate"), op.get("diagnosis_predicate"), *(op.get("predicates") or [])]:
                if name is not None and name not in predicates and not op.get("optional"):
                    raise KeyError(f"Tokenization op {op['op']!r} needs predicate {name!r}, which is not defined")

    # ---- input preparation ---------------------------------------------------------------------------

    def prepare(self, df: pl.DataFrame, src_offset: int) -> pl.DataFrame:
        """Standard columns, source ids and raw codes; stable sort by subject and time (static rows first)."""
        for column, dtype in (("numeric_value", pl.Float32), ("text_value", pl.String)):
            if column not in df.columns:
                df = df.with_columns(pl.lit(None, dtype=dtype).alias(column))
        extra = [c for c in self.spec.columns if c in df.columns]
        df = df.with_columns(pl.col(c).cast(pl.String) for c in extra if df.schema[c] == pl.Null)
        return (
            df.select(*BASE_COLUMNS, *extra)
            .with_columns(
                pl.col("subject_id").cast(pl.Int64),
                pl.col("time").cast(pl.Datetime("us")),
                pl.col("code").cast(pl.String),
                pl.col("numeric_value").cast(pl.Float32),
                pl.col("text_value").cast(pl.String),
            )
            .with_row_index(SRC, offset=src_offset)
            .with_columns(pl.col(SRC).cast(pl.Int64), pl.col("code").alias(RAW_CODE), pl.lit(True).alias(PRIMARY))
            .sort(["subject_id", "time"], maintain_order=True, nulls_last=False)
        )

    # ---- ops -----------------------------------------------------------------------------------------

    def _context(self) -> OpContext:
        return OpContext(self.predicates, self.state.counts, self.state.vocab)

    def _apply(self, df: pl.DataFrame, op: Mapping[str, Any]) -> pl.DataFrame:
        if op["op"] == "fit_counts":
            return df
        if op["op"] == "fit_quantiles":
            quantiles = self.state.quantiles or {}
            return transform_to_quantiles(df, code_quantiles=quantiles) if quantiles else df
        if op.get("optional") and any(
            name not in self.predicates
            for name in [op.get("predicate"), *(op.get("predicates") or [])] if name is not None
        ):
            return df
        return OPS[op["op"]](df, op, self._context())

    def _segments(self) -> list[tuple[list[Mapping[str, Any]], str | None]]:
        """Ops split at fit points: [(ops before the point, the fit op name or None for the end)]."""
        segments, current = [], []
        for op in self.spec.ops:
            current.append(op)
            if op["op"] in FIT_OPS:
                segments.append((current, op["op"]))
                current = []
        segments.append((current, None))
        return segments

    def run_ops(self, df: pl.DataFrame) -> pl.DataFrame:
        for op in self.spec.ops:
            df = self._apply(df, op)
        return df

    # ---- the fixed ETHOS tail ------------------------------------------------------------------------

    def _is_static(self) -> pl.Expr:
        return (
            pl.col("time").is_null()
            | (pl.col("code") == BIRTH)
            | static_prefix(pl.col("code")).is_in(list(self.spec.static_attributes))
        )

    def timeline(self, df: pl.DataFrame, keep: tuple[str, ...] = ()) -> pl.DataFrame:
        """Timeline rows with ETHOS time-interval tokens and TIMELINE_END, restricted to the vocabulary.

        ``keep``: out-of-vocabulary codes that still delimit gaps (decoding's history-end anchor); they are
        dropped after the interval tokens are placed.
        """
        events = df.filter(~self._is_static())
        vocab = None if self.state.vocab is None else set(self.state.vocab)
        if vocab is not None:  # Drop out-of-vocabulary events before measuring the gaps between events.
            events = events.filter(pl.col("code").is_in(list(vocab) + list(keep)))
        events = events.sort(["subject_id", "time"], maintain_order=True)
        if events.is_empty():
            return events
        out = inject_time_intervals(events, time_intervals_spec=TIME_INTERVALS_SPEC)
        if vocab is not None:
            out = out.filter(pl.col("code").is_in(list(vocab)))
        return out

    def static_data(self, df: pl.DataFrame, subjects: Iterable[int]) -> dict[int, dict[str, dict]]:
        """ETHOS ``StaticDataCollector``: per subject and static prefix, codes and times (µs) in time order.

        Every subject gets every fitted prefix: a missing one is ``<PREFIX>//UNKNOWN`` (ETHOS fills all but
        birth this way; a missing birth becomes ``MEDS_BIRTH//UNKNOWN``, an extension, see the report).
        """
        prefixes = self.state.static_prefixes
        vocab = None if self.state.vocab is None else set(self.state.vocab)
        static = df.filter(self._is_static()).with_columns(static_prefix(pl.col("code")).alias("_prefix"))
        if vocab is not None:
            static = static.filter((pl.col("code") == BIRTH) | pl.col("code").is_in(list(vocab)))
        grouped = (
            static.with_columns(pl.col("time").cast(pl.Int64))
            .group_by("subject_id", "_prefix", maintain_order=True)
            .agg("code", "time")
        )
        data: dict[int, dict[str, dict]] = {int(s): {} for s in subjects}
        for row in grouped.iter_rows(named=True):
            if row["_prefix"] in prefixes and row["subject_id"] in data:
                data[row["subject_id"]][row["_prefix"]] = {"code": row["code"], "time": row["time"]}
        for subject in data.values():
            for prefix in prefixes:
                if prefix not in subject:
                    code = UNKNOWN_BIRTH if prefix == BIRTH else f"{prefix}//UNKNOWN"
                    subject[prefix] = {"code": [code], "time": [None]}
        return {s: {p: v[p] for p in prefixes} for s, v in data.items()}  # ETHOS keeps prefixes sorted

    # ---- fitting -------------------------------------------------------------------------------------

    def fit(self, train: list[pl.DataFrame], work: Path) -> list[pl.DataFrame]:
        """Fit every statistic on the prepared training shards; return their final (post-ops) frames."""
        frames = train
        for ops, fit_op in self._segments():
            for op in ops:
                if op["op"] not in FIT_OPS:
                    frames = [self._apply(f, op) for f in frames]
            if fit_op == "fit_counts":
                self.state.counts = _ordered_counts(frames)
            elif fit_op == "fit_quantiles":
                self.state.quantiles = self._fit_quantiles(frames, work)
                frames = [self._apply(f, {"op": "fit_quantiles"}) for f in frames]
        if any(f.filter(pl.col("code").str.starts_with(QUANTILE_MARKER)).height for f in frames):
            raise ValueError("Quantile markers remain after the ops; the spec needs a fit_quantiles op after them")
        static = pl.concat([f.filter(self._is_static()) for f in frames])
        prefixes = set(static.select(static_prefix(pl.col("code"))).to_series().to_list())
        self.state.static_prefixes = sorted(prefixes)
        timelines = [self.timeline(f) for f in frames]
        self.state.interval_estimates = self._fit_intervals(timelines, work)
        self.state.vocab = self._fit_vocab(frames, timelines)
        return frames

    def _fit_quantiles(self, frames: list[pl.DataFrame], work: Path) -> dict[str, list[float]]:
        directory = Path(tempfile.mkdtemp(dir=work))
        paths = []
        for i, frame in enumerate(frames):
            path = directory / f"{i}.parquet"
            Quantizator(frame, code_prefixes=[QUANTILE_MARKER]).write_parquet(path)
            paths.append(path)
        Quantizator.agg(in_fps=paths, out_fp=directory / "q.json", num_quantiles=self.num_quantiles)
        quantiles = json.loads((directory / "q.json").read_text())
        shutil.rmtree(directory)
        return {code: [float(v) for v in values if v is not None] for code, values in quantiles.items()}

    def _fit_intervals(self, timelines: list[pl.DataFrame], work: Path) -> dict[str, dict[str, float]]:
        directory = Path(tempfile.mkdtemp(dir=work))
        paths = []
        for i, frame in enumerate(t for t in timelines if not t.is_empty()):
            path = directory / f"{i}.parquet"
            IntervalEstimator(frame, time_intervals_spec=TIME_INTERVALS_SPEC).write_parquet(path)
            paths.append(path)
        if not paths:
            shutil.rmtree(directory)
            return {"mean": {}}
        IntervalEstimator.agg(in_fps=paths, out_fp=directory / "i.json")
        estimates = json.loads((directory / "i.json").read_text())
        shutil.rmtree(directory)
        return estimates

    def _fit_vocab(self, frames: list[pl.DataFrame], timelines: list[pl.DataFrame]) -> list[str]:
        """ETHOS order: sorted static codes (without MEDS_BIRTH), then timeline codes by train count.

        Additions so every split tokenizes without unknown-token errors: ``<PREFIX>//UNKNOWN`` for every static
        prefix, ``MEDS_BIRTH//UNKNOWN`` and ``Q1..Qn`` (ETHOS's age tokens) when birth is a static prefix.
        """
        static_codes = set()
        for frame in frames:
            static_codes |= set(frame.filter(self._is_static())["code"].to_list())
        static_codes.discard(BIRTH)
        for prefix in self.state.static_prefixes:
            static_codes.add(UNKNOWN_BIRTH if prefix == BIRTH else f"{prefix}//UNKNOWN")
        vocab = Vocabulary()
        vocab.add_words(sorted(static_codes))
        if BIRTH in self.state.static_prefixes:
            vocab.add_words([f"Q{i}" for i in range(1, self.num_quantiles + 1)])
        vocab.add_words(list(_ordered_counts(timelines)))
        return list(vocab)

    # ---- persistence ---------------------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        state = {
            "counts": self.state.counts,
            "quantiles": self.state.quantiles,
            "static_prefixes": self.state.static_prefixes,
            "vocab": self.state.vocab,
            "interval_estimates": self.state.interval_estimates,
            "num_quantiles": self.num_quantiles,
            "spec": self.spec.to_dict(),
            "predicates": dict(self.predicates),
        }
        (directory / "tokenizer.json").write_text(json.dumps(state))

    @classmethod
    def load(cls, directory: Path) -> Tokenizer:
        state = json.loads((directory / "tokenizer.json").read_text())
        spec = state["spec"]
        return cls(
            TokenizationSpec(tuple(spec["ops"]), tuple(spec["static_attributes"]), tuple(spec["columns"])),
            state["predicates"],
            state["num_quantiles"],
            FittedState(state["counts"], state["quantiles"], state["static_prefixes"], state["vocab"],
                        state["interval_estimates"]),
        )


def write_ethos_split(
    tokenizer: Tokenizer, frames: list[pl.DataFrame], subjects: list[int], directory: Path
) -> list[pl.DataFrame]:
    """Write one split in ETHOS-ARES's tokenized-dataset layout; return its timeline frames.

    Layout read by ETHOS's ``TimelineDataset``: ``<i>.safetensors`` shards (ETHOS ``tensorize``),
    ``vocab_t<N>.csv``, ``static_data.pickle`` and ``interval_estimates.json``; plus ``quantiles.json``.
    """
    from ._timeline import tensorize

    directory.mkdir(parents=True, exist_ok=True)
    vocab = Vocabulary(tokenizer.state.vocab)
    vocab.dump(directory)
    (directory / "interval_estimates.json").write_text(json.dumps(tokenizer.state.interval_estimates))
    (directory / "quantiles.json").write_text(json.dumps(tokenizer.state.quantiles or {}))
    static = {}
    timelines = []
    for i, frame in enumerate(frames):
        timeline = tokenizer.timeline(frame)
        timelines.append(timeline)
        tensorize(timeline, directory / f"{i}.safetensors", vocab)
    for frame in frames:
        shard_subjects = frame["subject_id"].unique().to_list()
        static.update(tokenizer.static_data(frame, shard_subjects))
    for subject in subjects:  # Subjects whose every event was filtered still get a (fully unknown) context.
        if subject not in static:
            static.update(tokenizer.static_data(frames[0].head(0), [subject]))
    with (directory / "static_data.pickle").open("wb") as f:
        pickle.dump(static, f)
    return timelines


def read_meds_split(meds_dir: Path, split: str) -> list[Path]:
    """Every MEDS shard of a split, in a stable order (nested shard directories allowed)."""
    return sorted((Path(meds_dir) / "data" / split).rglob("*.parquet"))


def load_tokenization(spec_file: Path | None, predicates_file: Path | None) -> tuple[TokenizationSpec, dict]:
    return TokenizationSpec.load(spec_file), load_predicates(predicates_file)
