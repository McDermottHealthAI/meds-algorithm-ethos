"""``preprocess_data``: tokenize a MEDS dataset the ETHOS-ARES way, fitting only on ``train``.

Payload (``ethos-tokenized/v1``)::

    ethos/<split>/          ETHOS-ARES tokenized dataset (read by ETHOS's TimelineDataset)
    state/tokenizer.json    fitted tokenizer state, spec and predicates (for re-tokenizing decoded events)
    state/decode_table.parquet  signature -> training source rows (see _decoding.py)
    splits.json             subjects per split, shard provenance, fitted-population identity
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import polars as pl

from ._decoding import build_decode_table
from ._tokenizer import SPLITS, Tokenizer, load_tokenization, read_meds_split, write_ethos_split

PAYLOAD_FORMAT, PAYLOAD_VERSION = "ethos-tokenized", 1


def _subjects(meds_dir: Path, split: str, shards: list[Path]) -> list[int]:
    splits_file = meds_dir / "metadata" / "subject_splits.parquet"
    if splits_file.is_file():
        frame = pl.read_parquet(splits_file)
        return sorted(frame.filter(pl.col("split") == split)["subject_id"].cast(pl.Int64).to_list())
    return sorted({s for p in shards for s in pl.read_parquet(p, columns=["subject_id"])["subject_id"].to_list()})


def preprocess(meds_dir: Path, predicates_file: Path | None, tokenization_file: Path | None,
               num_quantiles: int, sources_per_signature: int, output: Path) -> None:
    spec, predicates = load_tokenization(tokenization_file, predicates_file)
    tokenizer = Tokenizer(spec, predicates, num_quantiles)
    shards = {split: read_meds_split(meds_dir, split) for split in SPLITS}
    if not shards["train"]:
        raise FileNotFoundError(f"{meds_dir} has no data/train/*.parquet shards to fit the tokenizer on")
    offset, prepared = 0, {}
    for split in SPLITS:
        prepared[split] = []
        for path in shards[split]:
            frame = pl.read_parquet(path)
            prepared[split].append(tokenizer.prepare(frame, offset))
            offset += frame.height

    with tempfile.TemporaryDirectory(dir=output) as work:
        final_train = tokenizer.fit(prepared["train"], Path(work))
    tokenizer.save(output / "state")
    table = build_decode_table(tokenizer, prepared["train"], final_train, sources_per_signature)
    table.write_parquet(output / "state" / "decode_table.parquet")

    provenance = {"population": {"fitted_on": "train"}, "splits": {}}
    for split in SPLITS:
        frames = final_train if split == "train" else [tokenizer.run_ops(f) for f in prepared[split]]
        subjects = _subjects(meds_dir, split, shards[split])
        if frames:
            write_ethos_split(tokenizer, frames, subjects, output / "ethos" / split)
        provenance["splits"][split] = {
            "subjects": subjects,
            "shards": [str(p.relative_to(meds_dir)) for p in shards[split]],
        }
    digest = hashlib.sha256(json.dumps(provenance["splits"]["train"]["subjects"]).encode()).hexdigest()
    provenance["population"]["train_subjects_digest"] = f"sha256:{digest}"
    (output / "splits.json").write_text(json.dumps(provenance))
    for leftover in output.glob("tmp*"):
        shutil.rmtree(leftover, ignore_errors=True)
