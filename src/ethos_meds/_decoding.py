"""Decoding generated ETHOS tokens back into MEDS events, so that ETHOS is invariant to the decoding.

**Decoding table** (fitted on ``train``). Every timeline event of the training split is one *source* MEDS
row; the tokens it became form its *signature* (``[LAB//X, Q3]``, ``[HOSPITAL_ADMISSION,
ADMISSION_TYPE//EMERGENCY, INSURANCE//MEDICARE]``, ``[ICD//CM//<chapter>, ICD//CM//3-6//xx, ...]``). The table
keeps, per signature, up to ``decode_sources_per_signature`` of those source rows (deterministically chosen
by a hash of the source id), with every column the tokenizer reads.

A generated ``(code, Qk)`` pair whose decile never held a training value of that code (possible: the
vocabulary has both tokens) decodes to a training source of ``code`` with its value set inside decile ``k``'s
train-fitted bounds, which re-tokenizes to ``Qk``. These are counted as ``synthesized_values``.

**Decoding** parses a generated stream into signatures by greedy longest match, then turns each into a MEDS
event by drawing one of its training source rows (seeded). Time-interval runs become durations that
re-tokenize to the same tokens: ETHOS's train-fitted mean of the interval, clamped into the interval's own
range (for ``k`` repeats of the largest interval, into the range ETHOS rounds to ``k``).

**Invariance.** A sampled source re-tokenizes to its signature, and every decoded gap to its interval tokens,
so tokenizing ``history-end anchor + decoded events`` reproduces the generated stream whenever that stream is
one the tokenizer can produce. Streams outside that set (a token with no signature, interval runs ETHOS
never emits, an order a context-dependent transform would change) cannot be reproduced by any decoding;
``retokenize`` reports them, per sample, by direct comparison rather than by assumption.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

import re

from ._ops import PRIMARY, QUANTILE_MARKER, SRC
from ._tokenizer import BASE_COLUMNS, INTERVAL_LOWER_US, NON_EVENT_TOKENS, Tokenizer

LARGEST = max(INTERVAL_LOWER_US, key=INTERVAL_LOWER_US.get)
_ORDERED = sorted(INTERVAL_LOWER_US, key=INTERVAL_LOWER_US.get)
_UPPER_US = {a: INTERVAL_LOWER_US[b] - 1 for a, b in zip(_ORDERED, _ORDERED[1:], strict=False)}
TIMELINE_END = "TIMELINE_END"
ANCHOR_CODE = "__ETHOS_MEDS_HISTORY_END__"
_QUANTILE = re.compile(r"^Q\d+$")


def decode_table_part(tokenizer: Tokenizer, raw: pl.DataFrame, final: pl.DataFrame, k: int) -> pl.DataFrame:
    """One training shard's contribution: per signature, its ``k`` sources with the smallest source-id hash.

    ``raw``: the shard's prepared rows; ``final``: the same rows after every op. ``finalize_decode_table``
    merges parts exactly (the global ``k`` smallest hashes are among the parts' ``k`` smallest).
    """
    extra = [c for c in tokenizer.spec.columns if c in raw.columns]
    events = final.filter(~tokenizer._is_static()).sort(["subject_id", "time"], maintain_order=True)
    if events.is_empty():
        return pl.DataFrame()
    run = (pl.col(SRC) != pl.col(SRC).shift(1)).fill_null(True).cum_sum()
    signatures = events.with_columns(run.alias("_run")).group_by("_run", maintain_order=True).agg(
        pl.col(SRC).first(), pl.col("code").alias("signature")
    ).drop("_run")
    table = signatures.join(raw.select(SRC, *BASE_COLUMNS[2:], *extra), on=SRC, how="left")
    if tokenizer.state.vocab is not None:
        vocab = list(tokenizer.state.vocab)
        table = table.filter(pl.col("signature").list.eval(pl.element().is_in(vocab)).list.all())
    return (
        table.with_columns(pl.col(SRC).hash(17).alias("_h"), pl.len().over("signature").alias("_n"))
        .with_columns(pl.col("_h").rank("ordinal").over("signature").alias("_rank"))
        .filter(pl.col("_rank") <= k)
        .drop("_rank")
    )


def finalize_decode_table(parts: list[pl.DataFrame], k: int) -> pl.DataFrame:
    """Merge per-shard parts into the decoding table (signature -> up to ``k`` training source rows)."""
    parts = [p for p in parts if not p.is_empty()]
    if not parts:
        return pl.DataFrame(schema={"signature": pl.List(pl.String), "n_sources": pl.UInt32})
    table = pl.concat([p.with_columns(pl.lit(i).alias("_part")) for i, p in enumerate(parts)], how="diagonal_relaxed")
    totals = table.group_by("signature", "_part").agg(pl.col("_n").first()).group_by("signature").agg(
        pl.col("_n").sum().cast(pl.UInt32).alias("n_sources"))
    return (
        table.with_columns(pl.col("_h").rank("ordinal").over("signature").alias("_rank"))
        .filter(pl.col("_rank") <= k)
        .drop("_rank", "_n", "_part")
        .join(totals, on="signature", how="left")
        .sort("signature", "_h")
        .drop("_h")
    )


def interval_duration_us(run: Sequence[str], means: dict[str, float]) -> tuple[int, bool]:
    """Decoded gap (µs) for a run of interval tokens, and whether ETHOS can emit that run.

    >>> day = 86_400_000_000
    >>> round(interval_duration_us(["1d-2d"], {"1d-2d": 1.4 * day})[0] / day, 6)
    1.4
    >>> interval_duration_us(["1d-2d"], {"1d-2d": 3.0 * day})[0] < 2 * day   # clamped into [1d, 2d)
    True
    >>> d, ok = interval_duration_us(["=6mt"] * 3, {"=6mt": 400 * day}); ok, round(d / (180 * day))
    (True, 3)
    >>> interval_duration_us(["5m-15m", "2h-3h"], {})[1]
    False
    """
    if not run:
        return 0, True
    if set(run) == {LARGEST}:
        k, unit = len(run), INTERVAL_LOWER_US[LARGEST]
        mean = means.get(LARGEST, unit)
        low, high = max(unit, int((k - 0.5) * unit) + 1), int((k + 0.5) * unit) - 1
        return int(min(max(k * mean, low), high)), True
    if len(run) == 1:
        token = run[0]
        low, high = INTERVAL_LOWER_US[token], _UPPER_US[token]
        return int(min(max(means.get(token, low), low), high)), True
    return int(sum(means.get(t, INTERVAL_LOWER_US[t]) for t in run)), False


class CodeSystems:
    """Inverse of ETHOS-ARES's hierarchical code tokens, for code combinations absent from training.

    ETHOS emits an ICD-10-CM code as ``[ICD//CM//<category name>, ICD//CM//3-6//<chars 4-6>,
    ICD//CM//SFX//<rest>]``, an ICD-10-PCS code as its seven characters and a drug as one
    ``[ATC//<3>//<desc>, ATC//4//<c>, ATC//SFX//<2>]`` triple per ATC code. Every part is in the vocabulary, so
    a model can emit codes no training row had. This class rebuilds the code (with ETHOS-ARES's own maps:
    category name -> 3-character category; ATC code -> a drug name ETHOS maps to exactly that code) and
    writes it in the dataset's raw form through the op's ``raw_template``, which re-tokenizes to the same
    tokens. ICD-9 sources are always rebuilt as their ICD-10 equivalent.
    """

    def __init__(self, ops: Sequence[dict], vocab: Sequence[str] = ()):
        from ethos.tokenize.utils import unify_code_names

        self.vocab = frozenset(vocab)
        self.templates = {}
        for op in ops:
            if op["op"] == "icd" and op.get("raw_template"):
                self.templates[op["system"]] = op["raw_template"]
            if op["op"] == "atc" and op.get("raw_template"):
                self.templates["ATC"] = op["raw_template"]
        self.category = {}
        self.drug = {}
        self.single_atc: list[tuple[str, str]] = []  # (ATC code, drug) for drugs with exactly one ATC code
        if "CM" in self.templates:
            from ethos.tokenize.mappings import get_icd_cm_code_to_name_mapping

            names = {c: n for c, n in get_icd_cm_code_to_name_mapping().items() if len(c) == 3}
            frame = pl.DataFrame({"c": list(names), "n": list(names.values())}).with_columns(
                unify_code_names(pl.lit("ICD//CM//") + pl.col("n")).alias("t")
            ).sort("c")
            for code, token in zip(frame["c"], frame["t"], strict=True):
                self.category.setdefault(token, code)
        if "ATC" in self.templates:
            from ethos.tokenize.mappings import get_mimic_drug_name_to_atc_mapping

            for name, codes in sorted(get_mimic_drug_name_to_atc_mapping().items()):
                if len(codes) == 1:
                    self.drug.setdefault(codes[0], name)
                    self.single_atc.append((codes[0], name))

    @staticmethod
    def system(token: str) -> str | None:
        if token.startswith("ICD//CM//"):
            return "CM"
        if token.startswith("ICD//PCS//"):
            return "PCS"
        if token.startswith("ATC//"):
            return "ATC"
        return None

    @staticmethod
    def extent(tokens: Sequence[str], i: int) -> int:
        """End of the code starting at ``i`` under ETHOS's grammar for its system."""
        system = CodeSystems.system(tokens[i])
        j = i + 1
        if system == "CM":
            if not tokens[i].startswith(("ICD//CM//3-6//", "ICD//CM//SFX//")):
                if j < len(tokens) and tokens[j].startswith("ICD//CM//3-6//"):
                    j += 1
                    if j < len(tokens) and tokens[j].startswith("ICD//CM//SFX//"):
                        j += 1
            elif tokens[i].startswith("ICD//CM//3-6//") and j < len(tokens) and tokens[j].startswith(
                "ICD//CM//SFX//"
            ):
                j += 1
        elif system == "PCS":
            while j < len(tokens) and j - i < 7 and tokens[j].startswith("ICD//PCS//"):
                j += 1
        elif system == "ATC":
            if not tokens[i].startswith(("ATC//4//", "ATC//SFX//")):
                if j < len(tokens) and tokens[j].startswith("ATC//4//"):
                    j += 1
                    if j < len(tokens) and tokens[j].startswith("ATC//SFX//"):
                        j += 1
        return j

    def compose(self, tokens: Sequence[str]) -> str | None:
        """The raw MEDS code for one code's tokens, or None when it cannot be rebuilt."""
        system = self.system(tokens[0])
        template = self.templates.get(system)
        if template is None:
            return None
        if system == "CM":
            category = self.category.get(tokens[0])
            if category is None:
                return None
            rest = "".join(t.rsplit("//", 1)[1] for t in tokens[1:])
            return template.format(version=10, code=category + rest)
        if system == "PCS":
            if len(tokens) != 7:
                return None
            return template.format(version=10, code="".join(t.rsplit("//", 1)[1] for t in tokens))
        prefix = tokens[0].split("//")[1] + "".join(t.rsplit("//", 1)[1] for t in tokens[1:])
        if len(tokens) == 3:
            name = self.drug.get(prefix)
            return None if name is None else template.format(name=name)
        # ETHOS cut this drug's triple at its first out-of-vocabulary part: find a drug whose code does too.
        next_part = (lambda c: f"ATC//4//{c[3]}") if len(tokens) == 1 else (lambda c: f"ATC//SFX//{c[4:]}")
        for code, name in self.single_atc:
            if code.startswith(prefix) and len(code) > len(prefix) and next_part(code) not in self.vocab:
                return template.format(name=name)
        return None


@dataclass(frozen=True)
class DecodeTable:
    """In-memory decoding table: signature trie plus per-signature source rows."""

    signatures: dict[tuple[str, ...], int]
    max_length: int
    sources: list[pl.DataFrame]  # per signature id, its source rows (code, numeric_value, text_value, extras)
    means: dict[str, float]
    # code token -> (a signature id ``(code, Qj)`` whose sources carry numeric values, its decile breaks)
    valued: dict[str, tuple[int, list[float]]]
    # Tokens a transform derives from context (the discharges op's DRG//UNKNOWN): re-tokenization re-derives them.
    suffixes: frozenset[str]
    systems: CodeSystems

    @classmethod
    def from_frame(
        cls, table: pl.DataFrame, interval_means: dict[str, float], quantiles: dict[str, list[float]] | None = None,
        ops: Sequence[dict] = (), vocab: Sequence[str] = (),
    ) -> DecodeTable:
        signatures: dict[tuple[str, ...], int] = {}
        sources: list[pl.DataFrame] = []
        valued: dict[str, tuple[int, list[float]]] = {}
        for (signature,), rows in table.group_by("signature", maintain_order=True):
            sid = len(sources)
            signatures[tuple(signature)] = sid
            sources.append(rows.drop("signature", "n_sources", SRC))
            breaks = (quantiles or {}).get(QUANTILE_MARKER + signature[0])
            if (
                len(signature) == 2 and _QUANTILE.match(signature[1]) and breaks
                and rows["numeric_value"].is_not_null().all() and signature[0] not in valued
            ):
                valued[signature[0]] = (sid, sorted(breaks))
        suffixes = frozenset(op.get("unknown_drg_token", "DRG//UNKNOWN") for op in ops if op["op"] == "discharges")
        return cls(signatures, max((len(s) for s in signatures), default=0), sources, interval_means, valued,
                   suffixes, CodeSystems(ops, vocab))

    def _parse_code_run(self, tokens: Sequence[str], i: int) -> list[tuple[str, int, int]]:
        """Parse the hierarchical code(s) starting at ``i``, with any derived suffix tokens after them.

        ICD codes are one unit each. Consecutive ATC triples may be one drug (ETHOS emits one triple per ATC
        code of a drug) or several: the longest run of triples that is a training signature is taken, else
        one triple rebuilt through the drug map.
        """
        units = [(i, CodeSystems.extent(tokens, i))]
        if CodeSystems.system(tokens[i]) == "ATC":
            while units[-1][1] < len(tokens) and CodeSystems.system(tokens[units[-1][1]]) == "ATC" and not (
                tokens[units[-1][1]].startswith(("ATC//4//", "ATC//SFX//"))
            ):
                units.append((units[-1][1], CodeSystems.extent(tokens, units[-1][1])))
        items, u = [], 0
        while u < len(units):
            for v in range(len(units), u, -1):
                start, stop = units[u][0], units[v - 1][1]
                end = stop
                while end < len(tokens) and tokens[end] in self.suffixes:
                    end += 1
                sid = self.signatures.get(tuple(tokens[start:end])) or self.signatures.get(tuple(tokens[start:stop]))
                if sid is not None:
                    items.append((f"group:{sid}", start, end))
                    u = v
                    break
            else:
                start, stop = units[u]
                end = stop
                while end < len(tokens) and tokens[end] in self.suffixes:
                    end += 1
                items.append(("composed" if self.systems.compose(list(tokens[start:stop])) else "unmatched", start, end))
                u += 1
        return items

    def _value_in_bin(self, code: str, quantile_token: str) -> tuple[int, float] | None:
        """A training source of ``code`` and a value that ETHOS bins into ``quantile_token`` (Q1..Qn).

        ETHOS's bin is ``1 + #(breaks < value)``: bin k holds ``(b[k-2], b[k-1]]``, so ``b[k-1]`` itself (or,
        for the top bin, the next float32 above the last break) is in it.
        """
        if code not in self.valued:
            return None
        sid, breaks = self.valued[code]
        k = int(quantile_token[1:])
        if not 1 <= k <= len(breaks) + 1:
            return None
        if k <= len(breaks):
            value = np.float32(breaks[k - 1])
            if k > 1 and not value > np.float32(breaks[k - 2]):
                return None  # an empty bin (duplicate breaks): no value lands there
        else:
            value = np.nextafter(np.float32(breaks[-1]), np.float32(np.inf))
        return sid, float(value)

    def parse(self, tokens: Sequence[str]) -> list[tuple[str, int, int]]:
        """Items ``(kind, start, stop)``: ``interval``, ``end``, ``group:<id>``, ``valued``, ``composed``, ``unmatched``."""
        items, i = [], 0
        while i < len(tokens):
            token = tokens[i]
            if token in INTERVAL_LOWER_US:
                items.append(("interval", i, i + 1))
                i += 1
                continue
            if token == TIMELINE_END:
                items.append(("end", i, i + 1))
                break
            if CodeSystems.system(token):
                items.extend(self._parse_code_run(tokens, i))
                i = items[-1][2]
                continue
            for length in range(min(self.max_length, len(tokens) - i), 0, -1):
                sid = self.signatures.get(tuple(tokens[i : i + length]))
                if sid is not None:
                    items.append((f"group:{sid}", i, i + length))
                    i += length
                    break
                if length == 2 and _QUANTILE.match(tokens[i + 1]) and self._value_in_bin(token, tokens[i + 1]):
                    items.append(("valued", i, i + 2))  # (code, Qk) never seen together in training
                    i += 2
                    break
            else:
                items.append(("unmatched", i, i + 1))
                i += 1
        return items

    def decode(self, tokens: Sequence[str], start_us: int, rng: np.random.Generator) -> tuple[list[dict], dict]:
        """MEDS events for one generated stream starting after a history ending at ``start_us``.

        Returns the events (time in µs) and diagnostics: unmatched tokens, out-of-grammar interval runs.
        """
        events, run, now = [], [], start_us
        unmatched = bad_runs = synthesized = composed = 0
        for kind, start, stop in self.parse(tokens):
            if kind == "interval":
                run.append(tokens[start])
                continue
            if kind == "end":
                break
            gap, ok = interval_duration_us(run, self.means)
            bad_runs += not ok
            now += gap
            run = []
            if kind == "unmatched":
                unmatched += 1
                continue
            if kind == "composed":
                core = [t for t in tokens[start:stop] if t not in self.suffixes]
                composed += 1
                events.append({"time": now, "code": self.systems.compose(core), "numeric_value": None,
                               "text_value": None, "_token_start": start, "_token_stop": stop})
                continue
            if kind == "valued":
                sid, value = self._value_in_bin(tokens[start], tokens[start + 1])
                rows = self.sources[sid]
                row = {**rows.row(int(rng.integers(rows.height)), named=True), "numeric_value": value}
                synthesized += 1
                events.append({"time": now, **row, "_token_start": start, "_token_stop": stop})
                continue
            rows = self.sources[int(kind.split(":")[1])]
            row = rows.row(int(rng.integers(rows.height)), named=True)
            events.append({"time": now, **row, "_token_start": start, "_token_stop": stop})
        return events, {"unmatched_tokens": unmatched, "irregular_interval_runs": bad_runs,
                        "synthesized_values": synthesized, "composed_codes": composed,
                        "trailing_interval_tokens": len(run)}


def comparable_tokens(tokens: Sequence[str], stop_reason: str) -> list[str]:
    """The part of a generated stream decoding must reproduce.

    A stream cut by the token budget may end in interval tokens or a partial group that no event follows;
    those cannot become MEDS events, so the comparison covers the stream up to its last complete item.
    """
    tokens = list(tokens)
    if stop_reason == "max_new_tokens":
        while tokens and tokens[-1] in INTERVAL_LOWER_US:
            tokens.pop()
    return tokens


def retokenize(tokenizer: Tokenizer, decoded: pl.DataFrame, anchors: pl.DataFrame) -> dict[int, list[str]]:
    """Tokenize ``anchor + decoded events`` per pseudo subject with the frozen tokenizer (no static rows).

    ``decoded``: pseudo ``subject_id``, ``time`` and source columns; ``anchors``: ``subject_id``, ``time`` of
    the last history event. The anchor's own token is dropped (it is outside the vocabulary).
    """
    anchor_rows = anchors.select(
        pl.col("subject_id").cast(pl.Int64), pl.col("time").cast(pl.Datetime("us")),
        pl.lit(ANCHOR_CODE).alias("code"),
    )
    frame = pl.concat([anchor_rows, decoded.with_columns(pl.col("time").cast(pl.Datetime("us")))], how="diagonal_relaxed")
    frame = frame.sort(["subject_id", "time"], maintain_order=True)  # anchors first at equal times
    prepared = tokenizer.prepare(frame, 0)
    timeline = tokenizer.timeline(tokenizer.run_ops(prepared), keep=(ANCHOR_CODE,))
    tokens = timeline.group_by("subject_id", maintain_order=True).agg("code")
    out = {int(s): list(c) for s, c in tokens.iter_rows()}
    return {int(s): out.get(int(s), []) for s in anchors["subject_id"].to_list()}


def compare(generated: Sequence[str], stop_reason: str, retokenized: Sequence[str]) -> int | None:
    """First position where re-tokenized decoded events differ from the generated stream (None: identical).

    The tokenizer ends every timeline with TIMELINE_END; it counts only when the model generated it.
    """
    expected = comparable_tokens(generated, stop_reason)
    actual = list(retokenized)
    if actual and actual[-1] == TIMELINE_END and (not expected or expected[-1] != TIMELINE_END):
        actual = actual[:-1]
    for i, (a, b) in enumerate(zip(expected, actual, strict=False)):
        if a != b:
            return i
    return None if len(expected) == len(actual) else min(len(expected), len(actual))


__all__ = [
    "ANCHOR_CODE", "DecodeTable", "NON_EVENT_TOKENS", "PRIMARY", "decode_table_part", "finalize_decode_table", "compare",
    "comparable_tokens", "interval_duration_us", "retokenize",
]
