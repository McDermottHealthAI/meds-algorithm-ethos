"""ETHOS-ARES's ``TimelineDataset``, made safe for datasets without birth or static attributes.

ETHOS-ARES assumes every patient has ``MEDS_BIRTH`` and at least one static attribute (true of its MIMIC
extract): ``context_size`` is "number of static prefixes + 1" and a missing birth crashes. This subclass
computes the context size from the fitted static prefixes and renders an unknown birth as two
``MEDS_BIRTH//UNKNOWN`` tokens (the two slots age normally takes). On data where ETHOS's assumptions hold, it
produces exactly ETHOS's context. Everything else (sharded tensors, sampling windows, age tokens) is ETHOS's.
"""

from __future__ import annotations

import tempfile
from datetime import timedelta
from math import inf
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import torch as th
from ethos.constants import SpecialToken as ST
from ethos.datasets.base import TimelineDataset
from ethos.vocabulary import Vocabulary

BIRTH, UNKNOWN_BIRTH = str(ST.DOB), f"{ST.DOB}//UNKNOWN"


def context_size(static_entry: dict) -> int:
    """Context tokens for one patient's static data: age (birth) takes two, every other prefix one."""
    return sum(2 if prefix == BIRTH else 1 for prefix in static_entry)


def context_codes(static_entry: dict, time_at_start: int, num_quantiles: int) -> list[str]:
    """ETHOS ``TimelineDataset._get_patient_context`` for one patient at ``time_at_start`` (µs).

    >>> entry = {"GENDER": {"code": ["GENDER//F"], "time": [None]},
    ...          "MEDS_BIRTH": {"code": ["MEDS_BIRTH"], "time": [0]}}
    >>> context_codes(entry, int(40 * 365.25 * 86400e6), 10)
    ['GENDER//F', 'Q5', 'Q1']
    >>> context_codes({"MEDS_BIRTH": {"code": [UNKNOWN_BIRTH], "time": [None]}}, 0, 10)
    ['MEDS_BIRTH//UNKNOWN', 'MEDS_BIRTH//UNKNOWN']
    """
    ages = SimpleNamespace(_num_quantiles=num_quantiles)
    codes: list[str] = []
    for token in static_entry.values():
        if token["code"][0] == BIRTH:
            age = timedelta(microseconds=time_at_start - token["time"][0])
            codes.extend(TimelineDataset._age_to_tokens(ages, age.days / 365.25))
        elif token["code"][0] == UNKNOWN_BIRTH:
            codes.extend([UNKNOWN_BIRTH, UNKNOWN_BIRTH])
        else:
            codes.append(_known_at(token, time_at_start))
    return codes


def _known_at(token: dict, time_at_start: int) -> str:
    """The prefix's value known at ``time_at_start``: its latest row at or before it (undated rows are always
    known), else ``<PREFIX>//UNKNOWN``.

    Deviation from ETHOS (see IMPLEMENTATION_REPORT.md), which returns a single row whatever its time: a value
    first recorded after the window start (say, race from a later admission) would reveal that future record.

    >>> _known_at({"code": ["RACE//WHITE"], "time": [100]}, 50)
    'RACE//UNKNOWN'
    >>> _known_at({"code": ["RACE//WHITE"], "time": [100]}, 100)
    'RACE//WHITE'
    >>> _known_at({"code": ["RACE//A", "RACE//C"], "time": [None, None]}, 0)
    'RACE//C'
    >>> _known_at({"code": ["BMI//Q2", "BMI//Q5"], "time": [10, 30]}, 20)
    'BMI//Q2'
    """
    known = [(-inf if t is None else t, i) for i, t in enumerate(token["time"]) if t is None or t <= time_at_start]
    if not known:
        return token["code"][0].split("//")[0] + "//UNKNOWN"
    return token["code"][max(known)[1]]  # latest time; among equal times, the last row


class SafeTimelineDataset(TimelineDataset):
    """ETHOS ``TimelineDataset`` with the context size and birth handling described in the module docstring."""

    def __init__(self, input_dir, n_positions: int = 2048, is_encoder_decoder: bool = False):
        super().__init__(input_dir, n_positions, is_encoder_decoder)
        first = next(iter(self.static_data.values()), {})
        self.context_size = context_size(first)
        self.timeline_size = n_positions if is_encoder_decoder else n_positions - self.context_size

    def _get_patient_context(self, idx: int) -> th.Tensor:
        patient_id = self.patient_id_at_idx[idx].item()
        codes = context_codes(self.static_data[patient_id], self.times[idx].item(), self._num_quantiles)
        return th.tensor(self.vocab.encode(codes), dtype=th.long)


def tensorize(timeline: pl.DataFrame, out_fp: Path, vocab: Vocabulary) -> None:
    """ETHOS ``TimelineDataset.tensorize`` on an in-memory timeline (it reads a parquet path).

    ETHOS drops events before 1970 here (negative epoch times), and so does this port.
    """
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "timeline.parquet"
        timeline.select("subject_id", "time", "code").write_parquet(path)
        TimelineDataset.tensorize(path, out_fp, vocab)
