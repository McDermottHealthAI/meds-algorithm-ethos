"""Algorithm-owned profile execution and fitted-feature inspection adapters."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import polars as pl
from meds_algorithm.conformance.signal import CANARY_CODES
from meds_algorithm.conformance.types import E2EResult, MEDSDevRun

from ethos_meds.ethos_meds import create_repository

from .fixtures import TINY, build_e2e_dataset

STEPS = ("preprocess_data", "pretrain", "infer_trajectories", "predict_zero_shot_materialized")


def run_e2e(tmp_path, *, profile: str, **inputs):
    """Run all four steps through core's runner on the synthetic fixture (or the supplied inputs).

    Zero-shot steps read only index keys, so ``external_labels_dir`` (the real-data tier) and
    ``external_index_dir`` (the label-blind rerun) both serve as the index. Every step gets the same seed and
    configuration file; ETHOS seeds its training, sampling and decoding from it.

    Temporal cutoff: conformance also reruns this hook with ``external_meds_dir`` replaced by a copy in which
    every evaluated subject's events after its latest prediction time are rewritten
    (meds_algorithm.conformance.temporal.perturb_future); predictions must be bit-identical. It also calls
    this hook with a null-world dataset (``metadata/dataset.json`` names it ``null_world``; codes
    ``NULL//...``) whose future is independent of its past, and requires held-out AUROC at chance. Run that
    dataset with the same small, offline test settings as the fixture.
    """
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    seed = int(inputs.get("seed", 0))
    if inputs.get("external_meds_dir"):
        meds = Path(inputs["external_meds_dir"])
        canaries = dict(CANARY_CODES)
        criteria = inputs.get("external_task_criteria_file")
        predicates = inputs.get("external_predicates_file")
    else:
        meds, labels, criteria, predicates, canaries = build_e2e_dataset(tmp_path / "fixture", seed=seed)
        inputs.setdefault("external_index_dir", labels)
        inputs.setdefault("external_evaluation_labels_dir", labels)
    index = Path(inputs.get("external_index_dir") or inputs["external_labels_dir"])
    evaluation = inputs.get("external_evaluation_labels_dir") or inputs.get("external_labels_dir")
    splits = list(inputs.get("splits") or ["held_out"])
    config = tmp_path / "config.json"
    config.write_text(json.dumps(inputs.get("config") or TINY))
    common = {"config_file": str(config), "seed": seed}
    predicate_args = {"external_predicates_file": str(predicates)} if predicates else {}
    repository = create_repository()
    out = {step: tmp_path / name for step, name in zip(
        STEPS, ("data", "pretrained", "trajectories", "predictions"), strict=True)}
    repository.run("preprocess_data", {**common, **predicate_args, "external_meds_dir": str(meds),
                                       "output_data_dir": str(out["preprocess_data"])}, profile=profile)
    repository.run("pretrain", {**common, "input_data_dir": str(out["preprocess_data"]),
                                "output_pretrained_algorithm_dir": str(out["pretrain"])}, profile=profile)
    repository.run("infer_trajectories", {
        **common, "input_data_dir": str(out["preprocess_data"]),
        "input_pretrained_algorithm_dir": str(out["pretrain"]), "external_index_dir": str(index),
        "splits": splits, "output_trajectories_dir": str(out["infer_trajectories"]),
    }, profile=profile)
    predict = {
        **common, **predicate_args, "input_data_dir": str(out["preprocess_data"]),
        "input_trajectories_dir": str(out["infer_trajectories"]), "external_meds_dir": str(meds),
        "external_index_dir": str(index), "external_task_criteria_file": str(criteria), "splits": splits,
        "output_predictions_dir": str(out["predict_zero_shot_materialized"]),
    }
    if evaluation:
        predict["external_evaluation_labels_dir"] = str(evaluation)
    repository.run("predict_zero_shot_materialized", predict, profile=profile)
    recorded = {
        "seed": seed, "external_meds_dir": meds, "external_index_dir": index,
        "external_task_criteria_file": criteria, "splits": splits,
        **({"external_evaluation_labels_dir": evaluation} if evaluation else {}),
        **predicate_args,
    }
    return E2EResult(artifacts=dict(out), labels_dir=index, splits=splits, inputs=recorded, canaries=canaries)


def fitted_codes(artifacts: Mapping[str, Path]) -> set[str]:
    """Every code ETHOS fitted a statistic for: vocabulary, counts, decile breaks, decoding-table sources."""
    data = Path(artifacts["preprocess_data"])
    state = json.loads((data / "state" / "tokenizer.json").read_text())
    codes = set(state["vocab"]) | set(state.get("counts") or {}) | set(state.get("quantiles") or {})
    table = pl.read_parquet(data / "state" / "decode_table.parquet", columns=["signature", "code"])
    codes |= set(table["code"].to_list()) | {t for sig in table["signature"].to_list() for t in sig}
    return codes


def prepare_meds_dev_run(meds_dev, tmp_path, *, profile: str):
    """MEDS-DEV ``mode=full demo=true`` on the synthetic fixture, with its task and predicates."""
    tmp_path = Path(tmp_path)
    meds, labels, criteria, predicates, _ = build_e2e_dataset(tmp_path / "fixture", seed=0)
    output = tmp_path / "meds-dev-run"
    args = [
        "mode=full", "demo=true", f"dataset_dir={meds}", f"labels_dir={labels}", f"output_dir={output}",
        "dataset_name=synthetic", "task_name=signal_task", f"predicates_path={predicates}",
        f"task_criteria_path={criteria}",
    ]
    predictions = output / "synthetic" / "signal_task" / "predict" / "predictions"
    return MEDSDevRun(args=args, predictions_dir=predictions, labels_dir=labels, splits=["held_out"])
