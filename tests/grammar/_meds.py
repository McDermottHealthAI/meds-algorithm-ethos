"""The grammar as a MEDS dataset (after MEDS-EIC-AR's ``tests/grammar/_meds.py``).

Token ``SEP`` is code ``GRAMMAR//SEP``; ``PROGRAMS[name][i]`` is ``GRAMMAR//<name>_<i>`` (one
``//``, so the generic spec keeps each grammar code one token). Events are one hour
apart, so ETHOS tokenizes each gap as the ``45m-1h15m`` interval token. Each subject's prediction time is 30
minutes after its first ``SEP`` (never on an event).
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from ._grammar import PROGRAMS, SEP, multi_program_sequence

TOKEN_TO_CODE = {SEP: "GRAMMAR//SEP"} | {
    token: f"GRAMMAR//{name}_{i}" for name, program in PROGRAMS.items() for i, token in enumerate(program)
}
CODE_TO_TOKEN = {code: token for token, code in TOKEN_TO_CODE.items()}
GRAMMAR_INTERVAL = "45m-1h15m"


def build_grammar_dataset(root: Path, *, n_train: int, n_tuning: int, n_held_out: int, max_len: int,
                          seed: int = 0) -> tuple[Path, Path]:
    """Write MEDS data plus a keys-only index; return (MEDS dir, index dir)."""
    rng = random.Random(seed)
    base = datetime(2020, 1, 1)
    subject = 1
    assignments = []
    for split, n in (("train", n_train), ("tuning", n_tuning), ("held_out", n_held_out)):
        rows, index = [], []
        for _ in range(n):
            tokens = multi_program_sequence(rng, max_len)
            start = base + timedelta(days=rng.randrange(365))
            rows += [{"subject_id": subject, "time": start + timedelta(hours=i), "code": TOKEN_TO_CODE[t]}
                     for i, t in enumerate(tokens)]
            index.append({"subject_id": subject,
                          "prediction_time": start + timedelta(hours=tokens.index(SEP), minutes=30)})
            assignments.append({"subject_id": subject, "split": split})
            subject += 1
        (root / "meds" / "data" / split).mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows, schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String}).with_columns(
            pl.lit(None, dtype=pl.Float32).alias("numeric_value")
        ).write_parquet(root / "meds" / "data" / split / "0.parquet")
        (root / "index").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(index, schema={"subject_id": pl.Int64, "prediction_time": pl.Datetime("us")}).write_parquet(
            root / "index" / f"{split}.parquet"
        )
    (root / "meds" / "metadata").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(assignments, schema={"subject_id": pl.Int64, "split": pl.String}).write_parquet(
        root / "meds" / "metadata" / "subject_splits.parquet"
    )
    return root / "meds", root / "index"


def prompt_tokens(meds: Path, index: Path, split: str) -> dict[int, list[int]]:
    """Each subject's grammar tokens strictly before its prediction time (the FSM's starting state)."""
    events = pl.read_parquet(meds / "data" / split / "0.parquet")
    keys = pl.read_parquet(index / f"{split}.parquet")
    joined = events.join(keys, on="subject_id").filter(pl.col("time") < pl.col("prediction_time")).sort("time")
    return {s: [CODE_TO_TOKEN[c] for c in codes] for s, codes in
            joined.group_by("subject_id").agg(pl.col("code").sort_by("time")).iter_rows()}
