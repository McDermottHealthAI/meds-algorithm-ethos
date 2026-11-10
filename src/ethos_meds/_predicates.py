"""Event-level selection of MEDS rows by name, using the dataset predicates file (ACES syntax).

ETHOS-ARES selects the rows each tokenization transform rewrites by hard-coded MIMIC code prefixes. This port
binds those roles through the dataset predicates instead (``hospital_admission``, ``ICU_admission`` ...), so
the transforms run on any MEDS dataset whose predicates name the roles.

Only what event-level selection needs is supported: plain predicates (``code`` as a string, ``{regex: ...}``
or ``{any: [...]}``, plus ACES value bounds) and ``or(...)`` of them. ``and(...)`` is an ACES *timestamp*-level
conjunction with no event-level meaning, so it is rejected here. Task evaluation never uses this module: it
runs ACES itself in the isolated labeling environment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl
import yaml

_EXPR = re.compile(r"^\s*(or|and)\s*\((.*)\)\s*$")


def load_predicates(path: Path | None) -> dict[str, Any]:
    """Read the ``predicates`` mapping from an ACES predicates file (empty without a file).

    >>> load_predicates(None)
    {}
    """
    if path is None:
        return {}
    document = yaml.safe_load(Path(path).read_text()) or {}
    predicates = document.get("predicates", {}) if isinstance(document, dict) else {}
    if not isinstance(predicates, dict):
        raise ValueError(f"{path} must contain a 'predicates' mapping")
    return predicates


def _code_expr(spec: Any, code_column: str) -> pl.Expr:
    code = pl.col(code_column)
    if isinstance(spec, str):
        return code == spec
    if isinstance(spec, Mapping) and set(spec) == {"regex"}:
        return code.str.contains(spec["regex"])
    if isinstance(spec, Mapping) and set(spec) == {"any"}:
        return code.is_in([str(c) for c in spec["any"]])
    raise ValueError(f"Unsupported predicate code specification: {spec!r}")


def _value_expr(spec: Mapping[str, Any]) -> pl.Expr:
    value = pl.col("numeric_value")
    expr = pl.lit(True)
    if spec.get("value_min") is not None:
        bound = float(spec["value_min"])
        expr &= value >= bound if spec.get("value_min_inclusive", True) else value > bound
    if spec.get("value_max") is not None:
        bound = float(spec["value_max"])
        expr &= value <= bound if spec.get("value_max_inclusive", True) else value < bound
    return expr


def predicate_expr(predicates: Mapping[str, Any], name: str, code_column: str = "code") -> pl.Expr:
    """Return an event-level polars expression selecting the rows predicate ``name`` matches.

    >>> preds = {
    ...     "adm": {"code": {"regex": "^HOSPITAL_ADMISSION//"}},
    ...     "na": {"code": "LAB//NA", "value_max": 135, "value_max_inclusive": False},
    ...     "either": {"expr": "or(adm, na)"},
    ... }
    >>> df = pl.DataFrame({"code": ["HOSPITAL_ADMISSION//X", "LAB//NA", "LAB//NA", "Z"],
    ...                    "numeric_value": [None, 130.0, 140.0, None]})
    >>> df.select(predicate_expr(preds, "either")).to_series().to_list()
    [True, True, False, False]
    >>> predicate_expr({"both": {"expr": "and(a, b)"}}, "both")
    Traceback (most recent call last):
        ...
    ValueError: Predicate 'both' uses and(...), which has no event-level meaning for tokenization roles
    """
    if name not in predicates:
        raise KeyError(f"Predicate {name!r} is required by the tokenization spec but is not defined")
    spec = predicates[name]
    if "expr" in spec:
        match = _EXPR.match(spec["expr"])
        if match is None:
            raise ValueError(f"Unsupported derived predicate {name!r}: {spec['expr']!r}")
        if match.group(1) == "and":
            raise ValueError(
                f"Predicate {name!r} uses and(...), which has no event-level meaning for tokenization roles"
            )
        expr = pl.lit(False)
        for child in (part.strip() for part in match.group(2).split(",")):
            expr |= predicate_expr(predicates, child, code_column)
        return expr
    expr = _code_expr(spec["code"], code_column)
    if spec.get("value_min") is not None or spec.get("value_max") is not None:
        expr &= _value_expr(spec)
    return expr.fill_null(False)


def any_predicate_expr(
    predicates: Mapping[str, Any], names: list[str] | tuple[str, ...], code_column: str = "code"
) -> pl.Expr:
    """Rows matching any of ``names`` (no names selects nothing)."""
    expr = pl.lit(False)
    for name in names:
        expr |= predicate_expr(predicates, name, code_column)
    return expr
