"""Session fixtures for the end-to-end grammar tests: one dataset, one ETHOS training, two samplings."""

from __future__ import annotations

import json

import polars as pl
import pytest

from ethos_meds._trajectories import read
from ethos_meds.ethos_meds import create_repository

from ._meds import build_grammar_dataset

PROFILE = "zero_shot_materialized"
# Rolling generation: the budget (60 tokens) exceeds the window (n_positions=32) about twice over.
CONFIG = dict(
    n_positions=32, n_layer=2, n_head=4, n_embd=64, batch_size=32, gradient_accumulation_steps=1,
    max_iters=1500, eval_interval=500, warmup_iters=50, lr_decay_iters=1500, val_size=0.05, dropout=0.0,
    learning_rate=3e-3, min_learning_rate=3e-4, compile=False, dtype="float32", device="cpu",
    n_samples=8, max_new_tokens=60, generation_batch_size=3,
)


@pytest.fixture(scope="session")
def grammar_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("grammar")
    meds, index = build_grammar_dataset(root, n_train=256, n_tuning=8, n_held_out=16, max_len=120)
    return root, meds, index


@pytest.fixture(scope="session")
def grammar_model(grammar_data):
    root, meds, _ = grammar_data
    config = root / "config.json"
    config.write_text(json.dumps(CONFIG))
    repository = create_repository()
    repository.run("preprocess_data", {"external_meds_dir": str(meds), "output_data_dir": str(root / "data"),
                                       "config_file": str(config)}, profile=PROFILE)
    repository.run("pretrain", {"input_data_dir": str(root / "data"), "config_file": str(config),
                                "output_pretrained_algorithm_dir": str(root / "pretrained")}, profile=PROFILE)
    return root / "data", root / "pretrained"


def _generate(grammar_data, grammar_model, name: str, **overrides):
    root, _, index = grammar_data
    data, pretrained = grammar_model
    config = root / f"{name}.json"
    config.write_text(json.dumps({**CONFIG, **overrides}))
    create_repository().run("infer_trajectories", {
        "input_data_dir": str(data), "input_pretrained_algorithm_dir": str(pretrained),
        "external_index_dir": str(index), "splits": ["held_out"], "output_trajectories_dir": str(root / name),
        "config_file": str(config),
    }, profile=PROFILE)
    return root / name


@pytest.fixture(scope="session")
def sampled(grammar_data, grammar_model):
    return _generate(grammar_data, grammar_model, "sampled")


@pytest.fixture(scope="session")
def greedy(grammar_data, grammar_model):
    return _generate(grammar_data, grammar_model, "greedy", do_sample=False)


def read_samples(directory):
    vocab = json.loads((directory / "vocab.json").read_text())
    samples = read(directory, "samples")
    return samples.with_columns(pl.col("tokens").list.eval(pl.element().replace_strict(
        list(range(len(vocab))), vocab, default="<invalid>")).alias("codes"))
