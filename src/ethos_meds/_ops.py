"""ETHOS-ARES's tokenization transforms, bound to MEDS rows through predicates instead of MIMIC code prefixes.

ETHOS-ARES (``src/ethos/tokenize/mimic/preprocessors.py``) rewrites MIMIC rows selected by hard-coded code
prefixes, with MIMIC's literal category lists inside the code. Here every transform is an *op* configured by
a tokenization spec (``configs/tokenization/*.yaml``):

- rows are selected by a dataset predicate evaluated on the row's **original** MEDS code (``_raw_code``) and
  value, and only on rows that are still the primary row of their source event (``_primary``), so an op never
  re-selects the auxiliary tokens another op derived from the same row (ETHOS gets the same effect from
  prefixes); ops that refine tokens another op produced select by token prefix (``prefix``) instead;
- the literal lists and maps (admission types, discharge facilities, race groups, pain words, ...) are spec
  parameters; ``configs/tokenization/mimic_iv.yaml`` sets them to ETHOS-ARES's values.

Where ETHOS-ARES's function is dataset-independent once codes are canonical (ICD-9 -> ICD-10, the ICD-10-CM,
ICD-10-PCS and ATC hierarchies, death-before-discharge, the BMI join), the op canonicalizes the selected rows
and calls ETHOS-ARES's own function on them. Every op's output codes pass through ETHOS's
``unify_code_names``, as ETHOS's ``MatchAndRevise`` wrapper does.

Every row carries ``_src`` (its source event id), ``_raw_code`` and ``_primary`` through every op; these are
what decoding uses to map token groups back to source events (see ``_decoding.py``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl
from ethos.tokenize.utils import unify_code_names

from ._predicates import any_predicate_expr

IDX = "_ethos_meds_idx"
SRC, RAW_CODE, PRIMARY = "_src", "_raw_code", "_primary"
QUANTILE_MARKER = "QUANTILE//"  # Rows awaiting their train-fitted decile token (ETHOS's "LAB//Q//", ...).


@dataclass(frozen=True)
class OpContext:
    """What an op may read besides its rows: predicates and frozen train-fitted state."""

    predicates: Mapping[str, Any]
    counts: Mapping[str, int] | None  # train code counts after ``fit_counts`` (ETHOS CodeCounter)
    vocab: list[str] | None  # None while fitting on the training split


# --------------------------------------------------------------------------------------------------------
# The Match & Revise pattern (ETHOS ``tokenize/patterns.py``), selecting by expression instead of prefix.
# --------------------------------------------------------------------------------------------------------


def revise(
    df: pl.DataFrame,
    mask: pl.Expr,
    fn: Callable[[pl.DataFrame], pl.DataFrame],
    *,
    resort: bool = False,
    unify: bool = True,
    vocab: list[str] | None = None,
) -> pl.DataFrame:
    """Rewrite the rows ``mask`` selects with ``fn``, putting results back where their rows were.

    Mirrors ETHOS ``MatchAndRevise``: results are merged back by original row index (so ``fn`` must keep its
    output sorted by it), cast to the frame's schema, and their codes unified.

    >>> df = pl.DataFrame({"subject_id": [1, 1], "time": [1, 2], "code": ["a b", "c"]})
    >>> revise(df, pl.col("code") == "a b", lambda d: d)["code"].to_list()
    ['A_B', 'c']
    """
    df = df.with_row_index(IDX)
    selected = df.filter(mask)
    if selected.is_empty():
        return df.drop(IDX)
    rest = df.filter(~mask)
    new = fn(selected).select(df.columns).cast(df.collect_schema())
    if unify:
        new = new.with_columns(unify_code_names(pl.col("code")))
    if vocab is not None:  # ETHOS ``MatchAndRevise(apply_vocab=True)``, in the frozen (non-train) mode only
        new = new.filter(pl.col("code").is_in(vocab))
    if not new[IDX].is_sorted():
        raise ValueError("An op must keep its output sorted by the original row index")
    out = rest.merge_sorted(new, key=IDX)
    if resort:
        out = out.sort(["subject_id", "time"], maintain_order=True, nulls_last=False)
    return out.drop(IDX)


def explode_codes(df: pl.DataFrame, codes: pl.Expr, *other: str) -> pl.DataFrame:
    """Replace each row by one row per code in the list expression; only the first stays ``_primary``.

    Null codes (e.g. a template over a missing field) are dropped, as ETHOS does via later null filters.
    """
    out = df.with_columns(codes.alias("code")).with_columns(
        pl.int_ranges(pl.col("code").list.len()).alias("_pos")
    )
    out = out.explode("code", "_pos", *other)
    return (
        out.filter(pl.col("code").is_not_null())
        .with_columns((pl.col(PRIMARY) & (pl.col("_pos") == 0)).alias(PRIMARY))
        .drop("_pos")
    )


# --------------------------------------------------------------------------------------------------------
# Value rules: ordered (condition, value) pairs replacing ETHOS's literal ``when/then`` chains.
# --------------------------------------------------------------------------------------------------------


def _condition(spec: Mapping[str, Any], col: pl.Expr) -> pl.Expr:
    (kind, arg), *extra = spec.items()
    if extra:
        raise ValueError(f"A rule condition has exactly one test, got {dict(spec)}")
    match kind:
        case "in":
            return col.is_in([str(v) for v in arg])
        case "equals":
            return col == str(arg)
        case "endswith":
            return col.str.ends_with(str(arg))
        case "startswith":
            return col.str.starts_with(str(arg))
        case "regex":
            return col.str.contains(str(arg))
        case "contains_any":
            return col.str.contains_any([str(v) for v in arg])
        case "is_null":
            return col.is_null() if arg else col.is_not_null()
    raise ValueError(f"Unknown rule condition {kind!r}")


def _value(value: Any, col: pl.Expr) -> pl.Expr:
    if value is None:
        return pl.lit(None, dtype=pl.String)
    if value == "{value}":
        return col
    if value == "{first_word}":  # ETHOS race fallback: text before the first '/' or ' '
        return col.str.slice(0, col.str.find("/| "))
    return pl.lit(str(value))


def apply_rules(col: pl.Expr, rules: Sequence[Mapping[str, Any]] | None, otherwise: Any = "{value}") -> pl.Expr:
    """Map ``col`` through ordered rules ``[{when: {test: arg}, then: value}, ...]``.

    ``then``/``otherwise`` are literals, ``{value}`` (keep), ``{first_word}`` or null (drop).

    >>> rules = [{"when": {"endswith": "EMER."}, "then": "EMERGENCY"}, {"when": {"in": ["ELECTIVE"]},
    ...          "then": "SCHEDULED"}]
    >>> df = pl.DataFrame({"t": ["EW EMER.", "ELECTIVE", "OBS"]})
    >>> df.select(apply_rules(pl.col("t"), rules, "OBSERVATION")).to_series().to_list()
    ['EMERGENCY', 'SCHEDULED', 'OBSERVATION']
    """
    if not rules:
        return _value(otherwise, col)
    expr = None
    for rule in rules:
        cond, value = _condition(rule["when"], col), _value(rule.get("then"), col)
        expr = pl.when(cond).then(value) if expr is None else expr.when(cond).then(value)
    return expr.otherwise(_value(otherwise, col))




# --------------------------------------------------------------------------------------------------------
# Selection. Ops take (df, spec, ctx) and return df; ``spec`` is the op's mapping in the tokenization spec.
# --------------------------------------------------------------------------------------------------------


def vocab_of(spec: Mapping[str, Any], ctx: OpContext) -> list[str] | None:
    """The vocabulary an op filters its output to: ETHOS's ``apply_vocab=True`` transforms, frozen mode only."""
    return ctx.vocab if spec.get("apply_vocab") else None


def select(spec: Mapping[str, Any], ctx: OpContext) -> pl.Expr:
    """The rows an op rewrites.

    ``predicate``/``predicates``: dataset predicates on the source row's raw code and value, primary rows
    only. ``prefix``: current token prefixes (for ops refining tokens an earlier op produced).
    ``numeric_rows``: every primary row with a numeric value (the generic core's quantization).
    """
    if "prefix" in spec:
        prefixes = spec["prefix"] if isinstance(spec["prefix"], list) else [spec["prefix"]]
        expr = pl.lit(False)
        for prefix in prefixes:
            expr |= pl.col("code").str.starts_with(prefix)
        return expr.fill_null(False)
    if spec.get("numeric_rows"):
        return pl.col(PRIMARY) & pl.col("numeric_value").is_not_null()
    names = spec.get("predicates") or [spec["predicate"]]
    return pl.col(PRIMARY) & any_predicate_expr(ctx.predicates, names, code_column=RAW_CODE)


def _field(name: str, spec: Mapping[str, Any] | str, groups: set[str], columns: Sequence[str] = ()) -> pl.Expr:
    """A named value for templates: a regex group, a column, the text value or the code, then rules.

    A column the dataset lacks reads as null, so templates over it are omitted.
    """
    if isinstance(spec, str):
        spec = {"group": spec} if spec in groups else {"column": spec}
    if "group" in spec:
        col = pl.col(f"_g_{spec['group']}")
    elif "column" in spec:
        col = pl.col(spec["column"]).cast(pl.String) if spec["column"] in columns else pl.lit(None, pl.String)
    elif spec.get("text"):
        col = pl.col("text_value")
    else:
        col = pl.col("code")
    col = apply_rules(col, spec.get("rules"), spec.get("otherwise", "{value}"))
    if spec.get("integer"):
        col = col.cast(pl.Int64, strict=False).cast(pl.String)
    if spec.get("default") is not None:
        col = col.fill_null(pl.lit(str(spec["default"])))
    return col.alias(name)


_TEMPLATE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _template(template: str) -> pl.Expr:
    """``"ADMISSION_TYPE//{admission_type}"`` -> concatenation; null when any referenced field is null."""
    parts, last = [], 0
    for match in _TEMPLATE.finditer(template):
        if match.start() > last:
            parts.append(pl.lit(template[last : match.start()]))
        parts.append(pl.col(match.group(1)))
        last = match.end()
    if last < len(template):
        parts.append(pl.lit(template[last:]))
    if len(parts) == 1:
        return parts[0].cast(pl.String)
    return pl.concat_str(parts)  # concat_str yields null if any part is null


# --------------------------------------------------------------------------------------------------------
# Ops
# --------------------------------------------------------------------------------------------------------


def op_drop(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``filter_codes``: remove the selected rows."""
    return df.filter(~select(spec, ctx))


def op_require_numeric(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``LabData.retain_only_test_with_numeric_result``: keep selected rows only with a numeric value."""
    return revise(df, select(spec, ctx), lambda d: d.filter(pl.col("numeric_value").is_not_null()),
                  vocab=vocab_of(spec, ctx))


def op_rewrite(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """Rewrite each selected row into the token list ``tokens``.

    Covers ETHOS's transfers, DRG, hospital admission, ICU stay, ED registration and HCPCS transforms:
    ``pattern`` (regex with named groups, on the current code) extracts fields; rows it does not match are
    dropped, as are rows whose ``keep`` field is not listed. ``fields`` maps names to groups, columns or the
    text value through optional ``rules``. A template whose field is null is omitted.
    """
    pattern = re.compile(spec["pattern"]) if spec.get("pattern") else None
    groups = set(pattern.groupindex) if pattern else set()
    fields = dict(spec.get("fields", {}))
    for group in groups - set(fields):
        fields[group] = {"group": group}

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        if pattern is not None:
            d = d.filter(pl.col("code").str.contains(pattern.pattern))
            d = d.with_columns(
                pl.col("code").str.extract(pattern.pattern, pattern.groupindex[g]).alias(f"_g_{g}")
                for g in groups
            )
        d = d.with_columns(_field(name, f, groups, d.columns) for name, f in fields.items())
        for name, allowed in spec.get("keep", {}).items():
            d = d.filter(pl.col(name).is_in([str(v) for v in allowed]))
        tokens = pl.concat_list([_template(t) for t in spec["tokens"]])
        out = explode_codes(d, tokens)
        if "text" in spec:
            out = out.with_columns(_template(spec["text"]).alias("text_value"))
        return out.select(df.columns + [IDX])

    return revise(df, select(spec, ctx), fn, resort=bool(spec.get("resort")), vocab=vocab_of(spec, ctx))


def op_attributes(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``DemographicData.retrieve_demographics_from_hosp_adm``: copy columns into attribute rows.

    Each selected row is followed by one row per ``columns`` entry ``{NAME: column}`` with code ``NAME`` and
    the column's value as text; a later ``categorize`` op turns them into static attribute tokens.
    """
    columns = spec["columns"]

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        names = pl.concat_list(pl.col("code"), *[pl.lit(name) for name in columns])
        texts = pl.concat_list(pl.col("text_value"), *[
            pl.col(c).cast(pl.String) if c in d.columns else pl.lit(None, pl.String) for c in columns.values()])
        return explode_codes(d.with_columns(texts.alias("_texts")), names, "_texts").with_columns(
            pl.col("_texts").alias("text_value")
        ).select(df.columns + [IDX])

    return revise(df, select(spec, ctx), fn)


def op_categorize(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``process_race`` / ``process_marital_status``: map attribute text to ``output_prefix + category``.

    ``drop_null`` drops rows without text (marital). ``priority`` keeps one row per subject, choosing the
    category with the lowest priority (default 0) and the subject's first row otherwise, as ETHOS does for race.
    """
    prefix = spec["output_prefix"]

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        if spec.get("drop_null"):
            d = d.drop_nulls("text_value")
        d = d.with_columns(
            (pl.lit(prefix) + apply_rules(pl.col("text_value"), spec.get("rules"), spec.get("otherwise", "{value}")))
            .alias("code")
        )
        if "priority" in spec:
            priority = {str(k): int(v) for k, v in spec["priority"].items()}
            d = (
                d.group_by("subject_id", maintain_order=True)
                .agg(
                    pl.col("code")
                    .sort_by(pl.col("code").replace_strict(priority, default=0, return_dtype=pl.UInt8))
                    .first(),
                    pl.exclude("code").first(),
                )
                .select(d.columns)
            )
        return d.drop_nulls("code")

    return revise(df, select(spec, ctx), fn, vocab=vocab_of(spec, ctx))


def op_discharges(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``InpatientData.process_hospital_discharges``: discharge location tokens and ``DRG//UNKNOWN``.

    Selected rows: discharges (``predicate``), diagnoses (``diagnosis_predicate``) and DRG tokens
    (``drg_prefix``). The location comes from ``pattern``'s ``location`` group through ``rules``. A
    ``DRG//UNKNOWN`` token follows the last diagnosis of a stay, or a discharge, that no DRG token follows,
    with ETHOS-ARES's ED-extension refinement when ``ed_stay_column`` is present in the data. Deviation: the
    look-ahead stays within the rows of the same subject and time (ETHOS's crosses into later stays and the
    next subject of the shard, so later events could change an earlier stay's tokens).
    """
    discharge = select(spec, ctx)
    diagnosis = select({"predicate": spec["diagnosis_predicate"]}, ctx)
    drg_prefix = spec.get("drg_prefix", "DRG//")
    unknown = spec.get("unknown_drg_token", "DRG//UNKNOWN")
    token = spec.get("token", "HOSPITAL_DISCHARGE")
    location_prefix = spec.get("location_prefix", "DISCHARGE_LOCATION//")
    pattern = spec["pattern"]
    stay = spec.get("ed_stay_column")

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        d = d.with_columns(discharge.alias("_is_dc"), diagnosis.alias("_is_dx"))
        is_dc, is_dx, is_drg = pl.col("_is_dc"), pl.col("_is_dx"), pl.col("code").str.starts_with(drg_prefix)
        # ETHOS shifts over the whole shard, so a stay's DRG//UNKNOWN can depend on rows of a later stay (or of
        # the next subject). Here the look-ahead stops at the end of the rows sharing this subject and time (a
        # stay's discharge, diagnoses and DRG share its discharge time), which acts as ETHOS's end of shard: no
        # token is decided by later events. See the report.
        def ahead(expr: pl.Expr, fill: bool) -> pl.Expr:
            return expr.shift(-1).over("subject_id", "time").fill_null(fill)

        drg_following_diag = is_dx & ~ahead(is_drg, False)
        drg_following_disch = is_dc
        if stay is not None and stay in d.columns:
            drg_following_diag &= pl.col(stay).is_null() & ~ahead(is_dx & pl.col(stay).is_null(), False)
            drg_following_disch &= ahead(is_dc, True) | ahead(pl.col(stay).is_not_null(), True)
        else:
            drg_following_diag &= ~ahead(is_dx, False)
            drg_following_disch &= ahead(is_dc, True)
        location = apply_rules(
            pl.col("code").str.extract(pattern, 1), spec.get("rules"), spec.get("otherwise", "{value}")
        )
        d = d.with_columns(
            pl.when(is_dc)
            .then(pl.concat_list(pl.lit(token), pl.lit(location_prefix) + location))
            .otherwise(pl.concat_list("code"))
            .alias("_codes"),
            (drg_following_diag | drg_following_disch).alias("_drg_missing"),
        ).with_columns(
            pl.when("_drg_missing")
            .then(pl.concat_list("_codes", pl.lit(unknown)))
            .otherwise("_codes")
            .alias("_codes")
        )
        return explode_codes(d, pl.col("_codes")).select(df.columns + [IDX])

    mask = discharge | diagnosis | pl.col("code").str.starts_with(drg_prefix).fill_null(False)
    return revise(df, mask, fn)


def op_quantize(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """Mark selected numeric rows for decile tokens: ``[code_prefix + code, QUANTILE marker]``.

    ETHOS's labs (``top_n`` most frequent by the train ``fit_counts`` counts among codes starting with
    ``rank_prefix``), fluid outputs and vitals (``code_prefix: "VITAL//"``). ``text_numeric`` parses the
    value from text (BMI), ``range`` filters values and ``code`` renames the token. Rows without a value are
    dropped. The marker becomes ``Q1..Qn`` after ``fit_quantiles``.
    """
    code_prefix = spec.get("code_prefix", "")

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        if spec.get("text_numeric"):
            d = d.with_columns(
                pl.col("text_value").cast(pl.Float64, strict=False).alias("numeric_value"),
                pl.lit(None, dtype=pl.String).alias("text_value"),
            )
        d = d.filter(pl.col("numeric_value").is_not_null())
        if "range" in spec:
            low, high = spec["range"]
            d = d.filter(pl.col("numeric_value").is_between(low, high))
        if spec.get("top_n") is not None:
            if ctx.counts is None:
                raise ValueError("A quantize op with top_n needs a fit_counts op before it")
            ranked = [c for c in ctx.counts if c.startswith(spec["rank_prefix"])][: int(spec["top_n"])]
            d = d.filter(unify_code_names(pl.col("code")).is_in(ranked))
        code = pl.lit(spec["code"]) if "code" in spec else pl.lit(code_prefix) + pl.col("code")
        return explode_codes(d, pl.concat_list(code, pl.lit(QUANTILE_MARKER) + code)).select(df.columns + [IDX])

    return revise(df, select(spec, ctx), fn)


def op_top_numeric(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """Keep only the ``top_n`` numeric codes most frequent in train; drop every other quantized source event.

    The dataset-independent form of ETHOS's top-200 lab rule: ranks the codes awaiting a decile token by the
    train ``fit_counts`` counts of their quantile markers (so only rows with a value count), and removes all
    tokens of a source event whose code is not kept, as ETHOS drops the labs outside its top 200.

    >>> marker = QUANTILE_MARKER
    >>> df = pl.DataFrame({"_src": [0, 0, 1, 1, 2], "code": ["A", marker + "A", "B", marker + "B", "C"]})
    >>> ctx = OpContext({}, {marker + "A": 9, "C": 5, marker + "B": 2}, None)
    >>> op_top_numeric(df, {"top_n": 1}, ctx)["code"].to_list()
    ['A', 'QUANTILE//A', 'C']
    """
    if ctx.counts is None:
        raise ValueError("A top_numeric op needs a fit_counts op before it")
    kept = [c for c in ctx.counts if c.startswith(QUANTILE_MARKER)][: int(spec["top_n"])]
    dropped = pl.col("code").str.starts_with(QUANTILE_MARKER) & ~pl.col("code").is_in(kept)
    return df.filter(~dropped.any().over(SRC))


def op_split_codes(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """Split every timeline code on ``separator`` into one token per segment, namespaced by the first segment.

    The dataset-independent hierarchy: ``A//b//c`` -> ``[A//b, A//c]``, so codes sharing a component (a lab's
    unit, a medication's route, an admission's type) share its token. Codes with one separator are unchanged;
    static rows (null time, birth) and quantile markers are never split. A source event's tokens stay
    adjacent and in order, so they form its decoding signature.

    >>> df = pl.DataFrame({"subject_id": [1] * 4, "time": [None, 1, 1, 2], "_src": [0, 1, 2, 3],
    ...                    "_primary": [True] * 4, "code": ["RACE//A//B", "LAB//1//mg/dL", "Q3", "DX//I10"]})
    >>> op_split_codes(df, {}, OpContext({}, None, None))["code"].to_list()
    ['RACE//A//B', 'LAB//1', 'LAB//MG/DL', 'Q3', 'DX//I10']
    """
    sep = spec.get("separator", "//")
    mask = (
        pl.col("time").is_not_null()
        & (pl.col("code") != "MEDS_BIRTH")
        & ~pl.col("code").str.starts_with(QUANTILE_MARKER)
        & (pl.col("code").str.split(sep).list.eval(pl.element() != "").list.sum() > 2)
    ).fill_null(False)

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        parts = pl.col("code").str.split(sep).list.eval(pl.element().filter(pl.element() != ""))
        d = d.with_columns(parts.list.first().alias("_head"))
        out = explode_codes(d, parts.list.slice(1))
        return out.with_columns(pl.concat_str("_head", pl.lit(sep), "code").alias("code")).select(df.columns + [IDX])

    return revise(df, mask, fn)


def op_text_numeric(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``MeasurementData.process_pain``: parse a numeric value from free text, then quantize it.

    ``normalize`` (lowercase, ``strip_chars``, ``strip_suffix``) then ordered ``rules`` whose ``then`` is a
    number, ``{range_midpoint}`` ("4-5" -> 4.5, ETHOS's "<first>.5") or ``{digits}`` (digits only, the
    default). Values outside ``range`` are dropped.
    """
    norm = spec.get("normalize", {})

    def parse(col: pl.Expr) -> pl.Expr:
        expr = None
        for rule in spec.get("rules", []):
            then = rule["then"]
            if then == "{range_midpoint}":
                value = col.str.split("-").list.first().str.strip_chars() + pl.lit(".5")
            elif then == "{digits}":
                value = col.str.replace_all(r"\D", "")
            else:
                value = pl.lit(str(then))
            cond = _condition(rule["when"], col)
            expr = pl.when(cond).then(value) if expr is None else expr.when(cond).then(value)
        digits = col.str.replace_all(r"\D", "")
        return (digits if expr is None else expr.otherwise(digits)).cast(pl.Float64, strict=False)

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        text = pl.col("text_value")
        if norm.get("lowercase"):
            text = text.str.to_lowercase()
        if norm.get("strip_chars"):
            text = text.str.strip_chars(norm["strip_chars"])
        if norm.get("strip_suffix"):
            text = text.str.strip_suffix(norm["strip_suffix"])
        d = d.filter(pl.col("text_value").is_not_null()).with_columns(text.alias("text_value"))
        d = d.with_columns(parse(pl.col("text_value")).alias("numeric_value"))
        low, high = spec.get("range", (float("-inf"), float("inf")))
        d = d.filter(pl.col("numeric_value").is_between(low, high))
        code = pl.lit(spec["code"])
        return explode_codes(d, pl.concat_list(code, pl.lit(QUANTILE_MARKER) + code)).select(df.columns + [IDX])

    return revise(df, select(spec, ctx), fn)


def op_blood_pressure(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``MeasurementData.process_blood_pressure``: "S/D" text into one token plus two decile markers.

    A row with a numeric value holds the systolic there and the diastolic as text (ETHOS's ED case).
    """
    token = spec.get("token", "VITAL//BLOOD_PRESSURE")
    systolic, diastolic = spec.get("components", ["VITAL//SBP", "VITAL//DBP"])

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        parts = (
            pl.when(pl.col("numeric_value").is_null())
            .then(pl.col("text_value").str.split_exact("/", 1))
            .otherwise(
                pl.struct(
                    field_0=pl.col("numeric_value").cast(pl.Int64).cast(pl.String), field_1="text_value"
                )
            )
        )
        d = d.with_columns(parts.alias("_bp"))
        d = d.with_columns(
            pl.concat_list(pl.lit(None).cast(pl.Float64), pl.col("_bp").struct[0].cast(pl.Float64, strict=False),
                           pl.col("_bp").struct[1].cast(pl.Float64, strict=False)).alias("_values"),
            (pl.col("_bp").struct[0].cast(pl.String) + pl.lit("/") + pl.col("_bp").struct[1].cast(pl.String))
            .alias("text_value"),
        )
        codes = pl.concat_list(
            pl.lit(token), pl.lit(QUANTILE_MARKER + systolic), pl.lit(QUANTILE_MARKER + diastolic)
        )
        return (
            explode_codes(d, codes, "_values")
            .with_columns(pl.col("_values").alias("numeric_value"))
            .select(df.columns + [IDX])
        )

    return revise(df, select(spec, ctx), fn)


def op_integer_value(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``EdData.process_ed_acuity``: ``[code, "Q" + int(value)]`` without fitting (acuity is ordinal)."""

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        d = d.filter(pl.col("numeric_value").is_not_null())
        q = pl.lit("Q") + pl.col("numeric_value").cast(pl.UInt8).cast(pl.String)
        return explode_codes(d, pl.concat_list("code", q)).select(df.columns + [IDX])

    return revise(df, select(spec, ctx), fn)


def op_icd(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``DiagnosesData`` / ``ProcedureData``: ICD-9 -> ICD-10 and hierarchical ICD-10 tokens.

    ``pattern`` must capture ``version`` (9 or 10) and ``code``. Selected rows are canonicalized to ETHOS's
    ``ICD//CM//<version>`` (``system: CM``) or ``ICD//PCS//<version>`` (``system: PCS``) form with the code as
    text, and then ETHOS-ARES's own conversion and decomposition functions run on them, using its bundled maps.
    """
    from ethos.tokenize.mimic.preprocessors import DiagnosesData, ProcedureData

    system = spec["system"]
    pattern = spec["pattern"]
    group = re.compile(pattern).groupindex

    def canonical(d: pl.DataFrame) -> pl.DataFrame:
        d = d.filter(pl.col("code").str.contains(pattern))
        return d.with_columns(
            (pl.lit(f"ICD//{system}//") + pl.col("code").str.extract(pattern, group["version"])).alias("_c"),
            pl.col("code").str.extract(pattern, group["code"]).alias("text_value"),
        ).with_columns(pl.col("_c").alias("code")).drop("_c")

    df = revise(df, select(spec, ctx), canonical, unify=False)
    module = DiagnosesData if system == "CM" else ProcedureData
    df = module.convert_icd_9_to_10(df)
    return module.process_icd10(df, vocab=ctx.vocab)


def _longest_known_prefix(name: str, known: set[str]) -> str | None:
    words = [w for w in re.split(r"[\s\-/,]+", name.lower()) if w]
    for k in range(len(words), 0, -1):
        for joined in (" ".join(words[:k]), "-".join(words[:k])):
            if joined in known:
                return joined
    return None


def op_atc(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``MedicationData.convert_to_atc``: drug names to hierarchical ATC tokens.

    Selected rows are canonicalized to ETHOS's ``MEDICATION//<name>//Administered`` form (``pattern`` captures
    ``name``), then ETHOS-ARES's function runs with its bundled MIMIC drug-name-to-ATC map.

    ``name_match: longest_prefix`` (for product strings unlike MIMIC's drug names, e.g. NWICU's
    ``NOREPINEPHRINE BITARTRATE-D5W 4 MG/250 ML``) replaces each captured name with its longest leading run of
    words (split on spaces, ``-``, ``/`` and ``,``) that ETHOS's map knows, joined by spaces or by ``-``; names
    with no known prefix are kept as they are (and dropped by ETHOS, as before). The default, ``exact``, is
    ETHOS-ARES's own behavior.

    >>> _longest_known_prefix("NOREPINEPHRINE BITARTRATE-D5W 4 MG", {"norepinephrine bitartrate"})
    'norepinephrine bitartrate'
    >>> _longest_known_prefix("PIPERACILLIN-TAZOBACTAM-DEXTRS 3.375", {"piperacillin-tazobactam"})
    'piperacillin-tazobactam'
    >>> _longest_known_prefix("UNKNOWN DRUG", {"vancomycin"}) is None
    True
    """
    from ethos.tokenize.mappings import get_mimic_drug_name_to_atc_mapping
    from ethos.tokenize.mimic.preprocessors import MedicationData

    pattern = spec["pattern"]
    name = re.compile(pattern).groupindex["name"]
    match = spec.get("name_match", "exact")
    if match not in ("exact", "longest_prefix"):
        raise ValueError(f"atc name_match must be 'exact' or 'longest_prefix', got {match!r}")

    def canonical(d: pl.DataFrame) -> pl.DataFrame:
        d = d.filter(pl.col("code").str.contains(pattern)).with_columns(
            pl.col("code").str.extract(pattern, name).alias("_name"))
        if match == "longest_prefix":
            known = set(get_mimic_drug_name_to_atc_mapping())
            names = d["_name"].unique().drop_nulls().to_list()
            mapping = {n: p for n in names if (p := _longest_known_prefix(n, known)) is not None}
            d = d.with_columns(pl.col("_name").replace(mapping))
        return d.with_columns(
            (pl.lit("MEDICATION//") + pl.col("_name") + pl.lit("//Administered")).alias("code")
        ).drop("_name")

    df = revise(df, select(spec, ctx), canonical, unify=False)
    return MedicationData.convert_to_atc(df, vocab=ctx.vocab)


def op_death_before_discharge(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``DeathData.place_death_before_dc_if_same_time``, on canonical MEDS_DEATH/HOSPITAL_DISCHARGE."""
    from ethos.tokenize.mimic.preprocessors import DeathData

    return DeathData.place_death_before_dc_if_same_time(df)


def op_join_quantile(df: pl.DataFrame, spec, ctx: OpContext) -> pl.DataFrame:
    """ETHOS ``BMIData.join_token_and_quantile``: ``[CODE, Qk]`` -> ``CODE//Qk`` (for static attributes)."""
    code = spec["code"]

    def fn(d: pl.DataFrame) -> pl.DataFrame:
        follows = (pl.col("code") == code).shift(1)
        return d.with_columns(
            pl.when(follows).then(pl.lit(f"{code}//") + pl.col("code"))
            .when(pl.col("code") == code).then(None)
            .otherwise("code").alias("code")
        ).drop_nulls("code")

    is_q = pl.col("code").str.contains(r"^Q\d+$")
    return revise(df, (pl.col("code") == code) | is_q, fn)


OPS: dict[str, Callable[[pl.DataFrame, Mapping[str, Any], OpContext], pl.DataFrame]] = {
    "drop": op_drop,
    "require_numeric": op_require_numeric,
    "rewrite": op_rewrite,
    "attributes": op_attributes,
    "categorize": op_categorize,
    "discharges": op_discharges,
    "quantize": op_quantize,
    "text_numeric": op_text_numeric,
    "blood_pressure": op_blood_pressure,
    "integer_value": op_integer_value,
    "icd": op_icd,
    "atc": op_atc,
    "death_before_discharge": op_death_before_discharge,
    "join_quantile": op_join_quantile,
    "top_numeric": op_top_numeric,
    "split_codes": op_split_codes,
}
FIT_OPS = ("fit_counts", "fit_quantiles")
