"""ETHOS (ETHOS-ARES) as a ``zero_shot_materialized`` MEDS algorithm.

Lifecycle (ETHOS-ARES ``ethos_tokenize`` -> ``ethos_train`` -> ``ethos_infer``, made task independent):

1. ``preprocess_data``: ETHOS tokenization fitted on train (``_preprocess.py``, ``_tokenizer.py``, ``_ops.py``).
2. ``pretrain``: ETHOS-ARES's own training loop on the training split (``_train.py``).
3. ``infer_trajectories``: ETHOS sampling at every index key, decoded to MEDS events (``_generation.py``,
   ``_decoding.py``, ``_trajectories.py``). No task.
4. ``predict_zero_shot_materialized``: ACES on history + futures, averaged per key (``_predict.py``).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import polars as pl

from meds_algorithm import AlgorithmRepository, PayloadMetadata, ZeroShotMaterializedAlgorithm, read_index
from meds_algorithm.requests import (
    InferTrajectoriesRequest,
    PredictZeroShotMaterializedRequest,
    PreprocessDataRequest,
    PretrainRequest,
    StepRequest,
)

from .config import ETHOSConfig

DATA_FORMAT = ("ethos-tokenized", 1)
MODEL_FORMAT = ("ethos-gpt2", 1)
TRAJECTORIES_FORMAT = ("ethos-trajectories", 1)
PREDICTIONS_FORMAT = ("ethos-predictions", 1)
KEYS_PER_PART = 64  # index keys generated, decoded and written per part (bounds memory, not results)
# Settings that only shape sampling: a pretrained model may be sampled with other values (validate_inputs).
GENERATION_FIELDS = frozenset(
    {"n_samples", "temperature", "do_sample", "max_new_tokens", "generation_batch_size", "device",
     "preprocess_workers"}
)


def _payload(directory: Path) -> str:
    from meds_algorithm import read_manifest

    return read_manifest(directory)["artifact"]["payload_format"]


def _vocab(data_dir: Path) -> list[str]:
    return json.loads((data_dir / "state" / "tokenizer.json").read_text())["vocab"]


def _digest(value) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(value).encode()).hexdigest()


def training_overrides(c: ETHOSConfig, data: Path, out: Path) -> list[str]:
    """ETHOS-ARES ``ethos_train`` arguments (its ``configs/training.yaml`` names) for this configuration.

    ``batch_size`` is ETHOS's per-device microbatch; ``learning_rate``/``min_learning_rate`` its cosine schedule
    ends; ``weight_decay`` its AdamW decay; ``dropout`` its residual, embedding and attention dropout;
    ``capacity`` reaches the model through ``effective_n_embd``.
    """
    from ._generation import resolve_device

    return [
        f"data_fp={data}", f"val_size={c.val_size}", f"out_dir={out / 'run'}", "model_type=decoder",
        f"batch_size={c.batch_size}", f"n_positions={c.n_positions}", f"n_layer={c.n_layer}",
        f"n_head={c.n_head}", f"n_embd={c.effective_n_embd}", f"dropout={c.dropout}",
        f"activation={c.activation}", f"lr={c.learning_rate}", f"min_lr={c.min_learning_rate}",
        f"weight_decay={c.weight_decay}", f"beta1={c.beta1}", f"beta2={c.beta2}", f"grad_clip={c.grad_clip}",
        f"gradient_accumulation_steps={c.gradient_accumulation_steps}", f"warmup_iters={c.warmup_iters}",
        f"lr_decay_iters={c.lr_decay_iters}", f"max_iters={c.max_iters}", f"eval_interval={c.eval_interval}",
        f"log_interval={max(1, c.eval_interval // 10)}", f"device={resolve_device(c.device)}",
        f"dtype={c.dtype}", f"no_compile={not c.compile}", "wandb_log=false", f"hydra.run.dir={out / 'hydra'}",
    ]


def _indexed(request) -> pl.DataFrame:
    """The requested keys with their split (keys only, read through core's label-blind reader)."""
    parts = [read_index(request.index.directory, [s]).with_columns(pl.lit(s).alias("split"))
             for s in request.index.splits]
    return pl.concat(parts).with_columns(pl.col("subject_id").cast(pl.Int64),
                                         pl.col("prediction_time").cast(pl.Datetime("us")))


class ETHOS(ZeroShotMaterializedAlgorithm):
    """ETHOS-ARES: a GPT-2 decoder over ETHOS tokens, answering tasks by sampling patient futures."""

    name = "ethos_meds"
    config_type = ETHOSConfig

    # ---- compatibility --------------------------------------------------------------------------------

    def validate_inputs(self, request: StepRequest) -> None:
        """Payload formats, vocabulary identity, and configuration agreement with fitted inputs.

        Deliberate override of core's default (documented in IMPLEMENTATION_REPORT.md and tested): a fitted
        input must come from this algorithm with the same resolved configuration *except*
        ``GENERATION_FIELDS``, which change how futures are sampled but not the tokenizer or the weights.
        """
        current = {k: v for k, v in self.config.to_dict().items() if k not in GENERATION_FIELDS}
        for _, artifact in request.artifact_inputs():
            if artifact.kind.value.endswith("algorithm"):
                producer = artifact.read_manifest().get("algorithm", {})
                recorded = {k: v for k, v in (producer.get("config") or {}).items() if k not in GENERATION_FIELDS}
                if producer.get("name") != self.name or recorded != current:
                    raise ValueError("Fitted algorithm/configuration mismatch; load its recorded configuration")
        expected = {
            "data": DATA_FORMAT, "pretrained": MODEL_FORMAT, "trajectories": TRAJECTORIES_FORMAT,
        }
        for name, (fmt, version) in expected.items():
            artifact = getattr(request, name, None)
            if artifact is not None and _payload(artifact.directory) != f"{fmt}/v{version}":
                raise ValueError(f"{name} must be a {fmt}/v{version} payload, got {_payload(artifact.directory)}")
        data = getattr(request, "data", None)
        if data is None:
            return
        vocab = _digest(_vocab(data.directory))
        pretrained = getattr(request, "pretrained", None)
        if pretrained is not None:
            recorded = json.loads((pretrained.directory / "pretrain.json").read_text())["vocab_digest"]
            if recorded != vocab:
                raise ValueError("The pretrained ETHOS model was trained on another vocabulary than input_data_dir")
        trajectories = getattr(request, "trajectories", None)
        if trajectories is not None:
            recorded = json.loads((trajectories.directory / "generation.json").read_text())["vocab_digest"]
            if recorded != vocab:
                raise ValueError("The trajectories were generated over another vocabulary than input_data_dir")

    # ---- steps ----------------------------------------------------------------------------------------

    def preprocess_data(self, request: PreprocessDataRequest) -> PayloadMetadata:
        from ._preprocess import preprocess

        preprocess(Path(request.meds_dir), request.predicates_file, self.config.tokenization_file,
                   self.config.num_quantiles, self.config.decode_sources_per_signature, request.output.directory,
                   workers=self.config.preprocess_workers)
        return PayloadMetadata(*DATA_FORMAT)

    def pretrain(self, request: PretrainRequest) -> PayloadMetadata:
        c, out = self.config, request.output.directory
        data = request.data.directory / "ethos" / "train"
        overrides = training_overrides(c, data, out)
        started = time.monotonic()
        with (out / "train.log").open("w") as log:
            result = subprocess.run(
                [sys.executable, "-m", "ethos_meds._train", str(request.execution.seed), *overrides],
                stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONHASHSEED": str(request.execution.seed)},
            )
        if result.returncode:
            tail = (out / "train.log").read_text()[-4000:]
            raise RuntimeError(f"ETHOS training failed (exit {result.returncode}):\n{tail}")
        best = out / "run" / "best_model.pt"
        if not best.is_file():
            raise RuntimeError(f"ETHOS training wrote no best_model.pt; see {out / 'train.log'}")
        best.rename(out / "model.pt")
        (out / "run" / "recent_model.pt").unlink(missing_ok=True)  # optimizer state; not needed downstream
        import torch as th

        checkpoint = th.load(out / "model.pt", map_location="cpu", weights_only=False)
        n_params = sum(t.numel() for t in checkpoint["model"].values())
        from ._timeline import SafeTimelineDataset

        train_tokens = len(SafeTimelineDataset(data, n_positions=c.n_positions).tokens)
        (out / "pretrain.json").write_text(json.dumps({
            "vocab_digest": _digest(_vocab(request.data.directory)),
            "parameters": n_params,
            "iterations": c.max_iters,
            "best_iteration": checkpoint["iter_num"],
            "best_val_loss": float(checkpoint["best_val_loss"]),
            "tokens_per_iteration": c.gradient_accumulation_steps * c.batch_size * c.n_positions,
            "training_split_tokens": train_tokens,
            "train_seconds": time.monotonic() - started,
            "architecture": {"n_layer": c.n_layer, "n_head": c.n_head, "n_embd": c.effective_n_embd,
                             "n_positions": c.n_positions},
        }, indent=2))
        return PayloadMetadata(*MODEL_FORMAT)

    def infer_trajectories(self, request: InferTrajectoriesRequest) -> PayloadMetadata:
        from ._decoding import DecodeTable
        from ._generation import PromptBuilder, Sampler, generate, load_model, resolve_device
        from ._tokenizer import Tokenizer
        from ._trajectories import decode_samples, write_part, write_summary

        c, out = self.config, request.output.directory
        data = request.data.directory
        index = _indexed(request)
        device = resolve_device(c.device)
        tokenizer = Tokenizer.load(data / "state")
        builders = {s: PromptBuilder(data / "ethos" / s, c.n_positions) for s in request.index.splits}
        for split, builder in builders.items():
            missing = set(index.filter(pl.col("split") == split)["subject_id"].to_list()) - set(
                builder.dataset.static_data
            )
            if missing:
                raise ValueError(f"{len(missing)} {split} index subjects are not in the prepared {split} split")
        model = load_model(request.pretrained.directory / "model.pt", device, c.compile)
        sampler = Sampler(model, builders[request.index.splits[0]].vocab, n_positions=c.n_positions,
                          temperature=c.temperature, do_sample=c.do_sample, max_new_tokens=c.max_new_tokens,
                          batch_size=c.generation_batch_size, device=device, dtype=c.dtype)
        table = DecodeTable.from_frame(pl.read_parquet(data / "state" / "decode_table.parquet"),
                                       tokenizer.state.interval_estimates.get("mean", {}),
                                       tokenizer.state.quantiles, tokenizer.spec.ops, tokenizer.state.vocab)
        generation_seconds, parts = 0.0, []
        for part, begin in enumerate(range(0, index.height, KEYS_PER_PART)):
            chunk = index.slice(begin, KEYS_PER_PART)
            started = time.monotonic()
            prompts, samples = generate(chunk, builders, sampler, c.n_samples, request.execution.seed)
            generation_seconds += time.monotonic() - started
            sample_frame, events = decode_samples(tokenizer, table, prompts, samples, request.execution.seed)
            parts.append(write_part(out, part, prompts, sample_frame, events))
        write_summary(out, tokenizer.state.vocab, {
            "vocab_digest": _digest(tokenizer.state.vocab),
            "model_digest": "sha256:" + hashlib.sha256((request.pretrained.directory / "model.pt").read_bytes()).hexdigest(),
            "splits": list(request.index.splits),
            "n_samples": c.n_samples, "temperature": c.temperature, "do_sample": c.do_sample,
            "max_new_tokens": c.max_new_tokens, "n_positions": c.n_positions,
            "stop_policy": "MEDS_DEATH, TIMELINE_END, an undecodable padded id, or max_new_tokens; no time limit",
            "seed": request.execution.seed, "device": device,
            "generation_seconds": generation_seconds,
            "time_units": "decoded event times are absolute (µs since the epoch in samples/events)",
        }, parts)
        return PayloadMetadata(*TRAJECTORIES_FORMAT)

    def predict_zero_shot_materialized(self, request: PredictZeroShotMaterializedRequest) -> PayloadMetadata:
        from ._predict import predict

        index = _indexed(request)
        from ._trajectories import read

        generated = read(request.trajectories.directory, "samples", ["subject_id", "prediction_time"]).unique()
        requested = index.select("subject_id", "prediction_time")
        if generated.join(requested, on=["subject_id", "prediction_time"], how="anti").height or \
                requested.join(generated, on=["subject_id", "prediction_time"], how="anti").height:
            raise ValueError("The trajectories do not cover exactly the requested index keys")
        predict(Path(request.meds_dir), index, request.trajectories.directory, request.data.directory,
                request.task.criteria_file, request.task.predicates_file, request.output.directory)
        return PayloadMetadata(*PREDICTIONS_FORMAT)


# Declarative implementation/completion metadata, never fitted algorithms or mutable runtime state.
IMPLEMENTATIONS = {
    "zero_shot_materialized": ETHOS,
}
PROFILES = tuple(IMPLEMENTATIONS)
STUB_PROFILES: set[str] = set()


def create_repository():
    return AlgorithmRepository(IMPLEMENTATIONS, repo=Path(__file__).resolve().parents[2])
