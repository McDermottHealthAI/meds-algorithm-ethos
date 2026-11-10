"""SCOPE rescoring of stored ETHOS trajectories (Solo, McDermott et al., arXiv:2602.03730).

SCOPE scores a sampled future by the sum, over the positions where an outcome could still occur for the first
time, of the probability the sampler gave the outcome there, instead of by whether it occurred. It is unbiased
for the same probability as Monte Carlo and has lower variance. This mirrors ``meicar-scope`` for ETHOS:

- **Contexts.** ETHOS's sampler feeds ``context + timeline`` and, once the window holds ``n_positions``
  tokens, drops the oldest timeline token each step (``_generation.Sampler``). ``model_inputs`` rebuilds every
  step's input from ``prompts.parquet`` and the stored tokens; before the window fills, the inputs are prefixes
  of one sequence and one causal forward pass covers them. ``rescore`` returns, per position, each target
  set's probability and the sampled token's log probability, to compare with ``token_logprobs``.
- **Time.** ETHOS time advances on interval tokens; a token's current time is that of the token before it,
  with interval runs decoded as in ``_decoding`` (so SCOPE windows and the decoded MEDS events agree).
- **Targets.** A predicate's token set comes from the decoding table: the first tokens of every signature
  whose training sources all satisfy the predicate. First tokens whose signatures only partly satisfy it (a
  value bound inside a decile, a code mixing matching and non-matching sources) are returned separately;
  SCOPE over them needs the next token's distribution too and is not computed here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch as th

from ._decoding import interval_duration_us
from ._predicates import predicate_expr
from ._tokenizer import INTERVAL_LOWER_US


def model_inputs(context: Sequence[int], timeline: Sequence[int], generated: Sequence[int], n_positions: int):
    """``[(input_ids, first, stop)]``: forward ``input_ids``; its last ``stop - first`` logits predict
    ``generated[first:stop]`` (one group of prefix steps, then one entry per full-window step)."""
    width = n_positions - len(context)
    stream = list(timeline) + list(generated)
    full_from = max(0, width - len(timeline) + 1)  # first step whose input is a full window (after slides)
    groups = []
    prefix_steps = min(len(generated), full_from)
    if prefix_steps:
        groups.append((list(context) + stream[: len(timeline) + prefix_steps - 1], 0, prefix_steps))
    for i in range(prefix_steps, len(generated)):
        end = len(timeline) + i
        groups.append((list(context) + stream[end - width : end], i, i + 1))
    return groups


@th.inference_mode()
def rescore(model, prompt_context, prompt_timeline, generated, n_positions: int, sets: np.ndarray,
            temperature: float = 1.0, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Per generated position: probability of each target set ``[n, S]`` and the sampled token's log prob."""
    indicator = th.as_tensor(sets, dtype=th.float32, device=device)
    q = np.zeros((len(generated), sets.shape[1]), dtype=np.float64)
    logp = np.zeros(len(generated), dtype=np.float64)
    groups = model_inputs(prompt_context, prompt_timeline, generated, n_positions)
    full = [g for g in groups if g[2] - g[1] == 1 and len(g[0]) == n_positions]
    for ids, first, stop in [g for g in groups if g not in full]:
        logits = _all_logits(model, ids, device)
        rows = logits[len(ids) - (stop - first) : len(ids)] / temperature
        _fill(q, logp, rows, indicator, generated, first, stop, sets.shape[0])
    for begin in range(0, len(full), 256):
        chunk = full[begin : begin + 256]
        logits = model(th.tensor([g[0] for g in chunk], device=device)).logits[:, -1, :] / temperature
        for row, (_, first, stop) in zip(logits, chunk, strict=True):
            _fill(q, logp, row[None], indicator, generated, first, stop, sets.shape[0])
    return q, logp


def _all_logits(model, ids, device):
    """Logits at every position (ETHOS's model returns only the last unless labels are given)."""
    x = th.tensor([ids], device=device)
    transformer = model.transformer
    h = transformer.drop(transformer.wte(x) + transformer.wpe(model.pos[: x.size(1)]))
    for block in transformer.h:
        h = block(h)
    return model.lm_head(transformer.ln_f(h))[0]


def _fill(q, logp, rows, indicator, generated, first, stop, n_vocab):
    probs = th.softmax(rows.float()[:, :n_vocab], dim=-1)
    q[first:stop] = (probs @ indicator).cpu().numpy()
    picked = th.tensor(generated[first:stop], device=probs.device).clamp(max=n_vocab - 1)
    logp[first:stop] = th.log(probs.gather(1, picked[:, None])[:, 0]).cpu().numpy()


def token_times(tokens: Sequence[str], start_us: int, means: Mapping[str, float]) -> np.ndarray:
    """Clock after each token (µs): interval runs advance it as decoding does; other tokens keep it."""
    times, run, now, committed = np.empty(len(tokens), dtype=np.int64), [], start_us, start_us
    for i, token in enumerate(tokens):
        if token in INTERVAL_LOWER_US:
            run.append(token)
            now = committed + interval_duration_us(run, means)[0]
        else:
            committed, run = now, []
        times[i] = now
    return times


@dataclass(frozen=True)
class Target:
    """An outcome: a token set inside ``(prediction_time, prediction_time + horizon]`` (or open at the end)."""

    name: str
    tokens: np.ndarray  # bool [V]
    horizon_us: int
    closed: bool = True


def scope_and_hit(q: np.ndarray, times: np.ndarray, tokens: np.ndarray, prediction_us: int, target: Target):
    """(SCOPE sum, Monte Carlo hit) for one trajectory; ``q`` is the target set's probability per position."""
    current = np.empty(len(tokens), dtype=np.int64)
    current[0], current[1:] = np.iinfo(np.int64).min, times[:-1]
    end = prediction_us + target.horizon_us
    inside = (current > prediction_us) & ((current <= end) if target.closed else (current < end))
    hits = np.flatnonzero(inside & target.tokens[tokens])
    if len(hits):
        inside[hits[0] + 1 :] = False
    return float(q[inside].sum()), int(len(hits) > 0)


def predicate_tokens(table: pl.DataFrame, vocab: Sequence[str], predicates: Mapping, name: str):
    """(exact token indicator ``[V]``, partly matching first tokens) for predicate ``name``."""
    frame = table.select(pl.col("signature").list.first().alias("first"), "signature",
                         predicate_expr(predicates, name).alias("_m"))
    per_signature = frame.group_by("first", "signature").agg(pl.col("_m").mean())
    per_first = per_signature.group_by("first").agg(pl.col("_m").min().alias("lo"), pl.col("_m").max().alias("hi"))
    index = {t: i for i, t in enumerate(vocab)}
    exact = np.zeros(len(vocab), dtype=bool)
    for token in per_first.filter(pl.col("lo") == 1)["first"].to_list():
        exact[index[token]] = True
    partial = per_first.filter((pl.col("hi") > 0) & (pl.col("lo") < 1))["first"].to_list()
    return exact, partial
