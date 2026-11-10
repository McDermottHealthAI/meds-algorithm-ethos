"""ETHOS configuration. Defaults are ETHOS-ARES's (ipolharvard/ethos-ares@2d54383).

Sources: model/optimizer values from ``scripts/run_training.sh`` (the paper's training run) where it overrides
``src/ethos/configs/training.yaml``; tokenization from ``configs/tokenization.yaml``; sampling from
``configs/inference.yaml`` and the README's zero-shot example (``rep_num=32``). See IMPLEMENTATION_REPORT.md.

Capacity (core ``NNConfig``): the reference architecture is ETHOS-ARES's 6-layer, 12-head, 768-wide GPT-2
decoder. ``capacity`` scales the embedding width only: ``effective_n_embd = max(n_head, round(n_embd *
capacity / n_head) * n_head)``, so the width stays a positive multiple of the head count. Depth, heads and
context length are unchanged by capacity.
"""

from dataclasses import dataclass
from pathlib import Path

from meds_algorithm import NNConfig


@dataclass(frozen=True, kw_only=True)
class ETHOSConfig(NNConfig):
    """Frozen, validated ETHOS settings. See the module docstring for sources and the capacity mapping."""

    # --- Tokenization (preprocess_data) ---------------------------------------------------------------
    # Dataset tokenization spec (YAML): which predicates bind ETHOS's roles, and the dataset-specific value
    # maps of ETHOS-ARES's MIMIC transforms. None runs the dataset-independent ETHOS core only. Relative paths
    # resolve against the configuration file (core behavior). See configs/tokenization/.
    tokenization_file: Path | None = None
    num_quantiles: int = 10
    # Training source events kept per token signature, which decoding resamples from (see _decoding.py).
    decode_sources_per_signature: int = 256

    # --- Model (pretrain); reference architecture at capacity 1.0 -------------------------------------
    n_positions: int = 2048
    n_layer: int = 6
    n_head: int = 12
    n_embd: int = 768
    activation: str = "gelu"
    dropout: float = 0.3
    learning_rate: float = 6e-4
    min_learning_rate: float = 1e-5
    batch_size: int = 32
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    gradient_accumulation_steps: int = 16
    warmup_iters: int = 5000
    lr_decay_iters: int = 100000
    max_iters: int = 200000
    eval_interval: int = 1500
    # ETHOS semantics: a fraction in (0, 1) of the training tokens, or (>= 1) millions of tokens, taken from the
    # end of the training split for validation loss and best-checkpoint selection.
    val_size: float = 6.0
    dtype: str = "bfloat16"
    compile: bool = True

    # --- Generation (infer_trajectories) --------------------------------------------------------------
    n_samples: int = 32
    temperature: float = 1.0
    # Multinomial sampling as in ETHOS; False takes the argmax instead (deterministic grammar checks only).
    do_sample: bool = True
    # Task-independent stopping: MEDS_DEATH, TIMELINE_END, or this many generated tokens (no time limit).
    max_new_tokens: int = 10000
    generation_batch_size: int = 512

    # --- Execution (does not change results) ----------------------------------------------------------
    device: str = "auto"  # "auto" (cuda when available), "cpu", "cuda" or "cuda:<n>"
    preprocess_workers: int = 1  # processes tokenizing shards in parallel

    @property
    def effective_n_embd(self) -> int:
        """Embedding width after applying ``capacity`` (see module docstring).

        >>> ETHOSConfig().effective_n_embd
        768
        >>> ETHOSConfig(capacity=0.5).effective_n_embd
        384
        >>> ETHOSConfig(capacity=0.001).effective_n_embd
        12
        """
        return max(self.n_head, round(self.n_embd * self.capacity / self.n_head) * self.n_head)

    def validate(self):
        super().validate()
        positive = (
            "num_quantiles", "decode_sources_per_signature", "n_positions", "n_layer", "n_head", "n_embd",
            "gradient_accumulation_steps", "max_iters", "eval_interval", "n_samples", "max_new_tokens",
            "generation_batch_size", "preprocess_workers",
        )
        for name in positive:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.num_quantiles < 2:
            raise ValueError("num_quantiles must be at least 2")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if self.max_iters < self.eval_interval:
            raise ValueError("ETHOS saves checkpoints at eval_interval; max_iters must be >= eval_interval")
        if not 0 <= self.warmup_iters <= self.lr_decay_iters:
            raise ValueError("Need 0 <= warmup_iters <= lr_decay_iters")
        if not 0 < self.min_learning_rate <= self.learning_rate:
            raise ValueError("Need 0 < min_learning_rate <= learning_rate")
        if self.val_size <= 0:
            raise ValueError("val_size must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError("dtype must be float32, bfloat16 or float16")
        if self.activation not in ("gelu", "gelu_new", "relu", "silu"):
            raise ValueError("Unsupported activation")
        if not (self.device in ("auto", "cpu", "cuda") or self.device.startswith("cuda:")):
            raise ValueError("device must be auto, cpu, cuda or cuda:<n>")
