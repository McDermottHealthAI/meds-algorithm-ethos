"""SCOPE rescoring of stored ETHOS trajectories: exact context reconstruction and agreement with Monte Carlo.

Uses the grammar pipeline's model and sampled trajectories (60 generated tokens over a 32-token window, so
contexts slide). (1) Rebuilding every step's input from ``prompts.parquet`` must reproduce the probability the
sampler drew each token with (``token_logprobs``). (2) For "program C starts within 10 hours", SCOPE and Monte
Carlo estimate the same probability (means within sampling error) and SCOPE has lower per-trajectory variance.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from ethos_meds._generation import load_model
from ethos_meds._scope import Target, predicate_tokens, rescore, scope_and_hit, token_times
from ethos_meds._tokenizer import Tokenizer
from ethos_meds._trajectories import read

from .conftest import CONFIG

HOUR_US = 3_600_000_000


def test_scope_rebuilds_contexts_and_matches_monte_carlo(grammar_model, sampled):
    data, pretrained = grammar_model
    tokenizer = Tokenizer.load(data / "state")
    vocab = tokenizer.state.vocab
    model = load_model(pretrained / "model.pt", "cpu", False)
    prompts = read(sampled, "prompts")
    samples = read(sampled, "samples").join(prompts, on=["subject_id", "prediction_time"])
    table = pl.read_parquet(data / "state" / "decode_table.parquet")
    exact, partial = predicate_tokens(table, vocab, {"c": {"code": "GRAMMAR//C//0"}}, "c")
    assert np.flatnonzero(exact).tolist() == [vocab.index("GRAMMAR//C//0")] and partial == []
    target = Target("C starts within 10h", exact, 10 * HOUR_US)
    means = tokenizer.state.interval_estimates["mean"]
    worst, scope, hits = 0.0, [], []
    for row in samples.iter_rows(named=True):
        q, logp = rescore(model, row["context"], row["timeline"], row["tokens"], CONFIG["n_positions"],
                          exact[:, None], temperature=CONFIG.get("temperature", 1.0))
        worst = max(worst, float(np.abs(logp - np.array(row["token_logprobs"])).max()))
        tokens = np.array(row["tokens"])
        times = token_times([vocab[t] for t in tokens], int(np.datetime64(row["prompt_last_event_time"], "us")
                                                             .astype(np.int64)), means)
        s, h = scope_and_hit(q[:, 0], times, tokens, int(np.datetime64(row["prediction_time"], "us").astype(np.int64)),
                             target)
        scope.append(s)
        hits.append(h)
    assert worst < 1e-3, f"recomputed log probabilities differ from the sampler's by up to {worst}"
    scope, hits = np.array(scope), np.array(hits)
    standard_error = np.sqrt(hits.var() / len(hits) + scope.var() / len(scope))
    assert abs(scope.mean() - hits.mean()) < 3 * standard_error + 1e-9, (scope.mean(), hits.mean())
    assert scope.var() <= hits.var() + 1e-9
    assert json.loads((sampled / "generation.json").read_text())["n_positions"] == CONFIG["n_positions"]
