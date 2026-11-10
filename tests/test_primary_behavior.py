"""Primary behavior: ETHOS's sampled futures carry a pattern learned in pretraining into zero-shot predictions.

In the training split ``SIGNAL//POS`` is always followed an hour later by ``OUTCOME//EVENT``. Held-out
histories end either on ``SIGNAL//POS`` or on a background code, and the task asks whether the outcome occurs
within three hours of the prediction time. ETHOS must give the signal-ending histories clearly higher
probabilities. In the shuffled negative control the outcome follows random background codes at the same rate,
so the gap must vanish. Both runs use the real profile (tokenize, ETHOS training, sampling, decoding, ACES).
"""

import json

import polars as pl

from .e2e import run_e2e
from .fixtures import build_outcome_dataset

CONFIG = dict(
    n_positions=64, n_layer=2, n_head=4, n_embd=64, batch_size=32, gradient_accumulation_steps=1, max_iters=300,
    eval_interval=150, warmup_iters=20, lr_decay_iters=300, val_size=0.05, compile=False, dtype="float32",
    device="cpu", n_samples=16, max_new_tokens=8, learning_rate=3e-3, min_learning_rate=3e-4, dropout=0.0,
)


def _gap(tmp_path, profile, shuffled):
    meds, index, task = build_outcome_dataset(tmp_path / "fixture", shuffled=shuffled)
    result = run_e2e(tmp_path / "run", profile=profile, external_meds_dir=meds, external_index_dir=index,
                     external_task_criteria_file=task, splits=["held_out"], config=CONFIG)
    vocab = json.loads((result.artifacts["preprocess_data"] / "state" / "tokenizer.json").read_text())["vocab"]
    assert "SIGNAL//POS" in vocab and "OUTCOME//EVENT" in vocab, "the signal must reach ETHOS's vocabulary"
    predictions = pl.read_parquet(result.artifacts["predict_zero_shot_materialized"] / "predictions.parquet")
    last = pl.read_parquet(meds / "data" / "held_out" / "0.parquet").group_by("subject_id").agg(
        pl.col("code").sort_by("time").last().alias("last")
    )
    frame = predictions.join(last, on="subject_id")
    on_signal = frame.filter(pl.col("last") == "SIGNAL//POS")["predicted_boolean_probability"].mean()
    elsewhere = frame.filter(pl.col("last") != "SIGNAL//POS")["predicted_boolean_probability"].mean()
    return on_signal, elsewhere


def test_primary_behavior(profile, tmp_path):
    on_signal, elsewhere = _gap(tmp_path / "signal", profile, shuffled=False)
    assert on_signal > 0.5 and on_signal - elsewhere > 0.4, (on_signal, elsewhere)
    on_signal, elsewhere = _gap(tmp_path / "shuffled", profile, shuffled=True)
    assert abs(on_signal - elsewhere) < 0.25, (on_signal, elsewhere)
