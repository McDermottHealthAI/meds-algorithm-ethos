"""ETHOSConfig: validation, the capacity mapping, settings reaching ETHOS's training, the deliberate
generation-settings compatibility override, and fresh-process execution through the CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
import torch as th

from ethos_meds import ETHOSConfig
from ethos_meds.ethos_meds import create_repository, training_overrides

from .e2e import run_e2e
from .fixtures import TINY

PROFILE = "zero_shot_materialized"


@pytest.mark.parametrize(
    ("values", "message"),
    [({"capacity": 0}, "capacity"), ({"n_embd": 100}, "divisible"), ({"max_iters": 10, "eval_interval": 20},
     "eval_interval"), ({"temperature": 0}, "temperature"), ({"num_quantiles": 1}, "num_quantiles"),
     ({"device": "tpu"}, "device"), ({"dropout": 1.0}, "dropout")],
)
def test_invalid_settings_are_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        ETHOSConfig(**values)


def test_capacity_maps_to_embedding_width():
    assert [ETHOSConfig(capacity=c).effective_n_embd for c in (1.0, 0.5, 2.0, 1e-4)] == [768, 384, 1536, 12]
    assert ETHOSConfig(capacity=0.33).effective_n_embd % 12 == 0


def test_settings_reach_ethos_training_arguments(tmp_path):
    config = ETHOSConfig(capacity=0.5, batch_size=7, learning_rate=1e-3, min_learning_rate=1e-4,
                         weight_decay=0.2, dropout=0.15, device="cpu")
    arguments = dict(a.split("=", 1) for a in training_overrides(config, tmp_path / "d", tmp_path / "o"))
    assert {k: arguments[k] for k in ("n_embd", "batch_size", "lr", "min_lr", "weight_decay", "dropout")} == {
        "n_embd": "384", "batch_size": "7", "lr": "0.001", "min_lr": "0.0001", "weight_decay": "0.2",
        "dropout": "0.15"}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("config_run")
    return root, run_e2e(root / "run", profile=PROFILE, config={**TINY, "dropout": 0.1, "n_layer": 2})


def test_trained_model_has_the_configured_architecture(run):
    _, result = run
    checkpoint = th.load(result.artifacts["pretrain"] / "model.pt", map_location="cpu", weights_only=False)
    model = checkpoint["model_config"]
    assert (model.n_layer, model.n_head, model.n_embd, model.n_positions) == (2, 2, 32, 48)
    assert model.resid_pdrop == model.attn_pdrop == model.embd_pdrop == 0.1
    pretrain = json.loads((result.artifacts["pretrain"] / "pretrain.json").read_text())
    assert pretrain["parameters"] == sum(t.numel() for t in checkpoint["model"].values())


def _infer(result, out: Path, config: dict) -> None:
    path = out.parent / f"{out.name}.json"
    path.write_text(json.dumps(config))
    create_repository().run("infer_trajectories", {
        "input_data_dir": str(result.artifacts["preprocess_data"]),
        "input_pretrained_algorithm_dir": str(result.artifacts["pretrain"]),
        "external_index_dir": str(result.labels_dir), "splits": ["held_out"],
        "output_trajectories_dir": str(out), "config_file": str(path),
    }, profile=PROFILE)


def test_generation_settings_may_differ_but_model_settings_may_not(run):
    root, result = run
    base = {**TINY, "dropout": 0.1, "n_layer": 2}
    _infer(result, root / "more_samples", {**base, "n_samples": 5, "do_sample": False})
    assert pl.read_parquet(root / "more_samples" / "samples.parquet").height == 12 * 5
    with pytest.raises(ValueError, match="mismatch"):
        _infer(result, root / "other_model", {**base, "n_layer": 3})


def test_fresh_process_cli_reproduces_in_process_trajectories(run):
    """The saved request/config reload and execute in a new process, giving the same keyed samples."""
    root, result = run
    request = json.loads((result.artifacts["infer_trajectories"] / "request.json").read_text())
    config = result.artifacts["infer_trajectories"] / "config.json"
    out = root / "cli_trajectories"
    values = request["values"] if "values" in request else request
    subprocess.run([
        sys.executable, "-m", "ethos_meds", "infer_trajectories", "--profile", PROFILE,
        f"input_data_dir={result.artifacts['preprocess_data']}",
        f"input_pretrained_algorithm_dir={result.artifacts['pretrain']}",
        f"external_index_dir={values['index']['directory']}", "splits=[held_out]",
        f"output_trajectories_dir={out}", f"config_file={config}", f"seed={values['execution']['seed']}",
    ], check=True, capture_output=True)
    keys = ["subject_id", "prediction_time", "sample"]
    original = pl.read_parquet(result.artifacts["infer_trajectories"] / "samples.parquet").sort(keys)
    fresh = pl.read_parquet(out / "samples.parquet").sort(keys)
    assert original.select(*keys, "tokens").equals(fresh.select(*keys, "tokens"))
