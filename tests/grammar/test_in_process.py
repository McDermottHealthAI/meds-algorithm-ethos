"""ETHOS's model and this port's sampling loop on the raw grammar (no MEDS), across many sliding windows.

ETHOS-ARES's ``GPT2LMNoBiasModel`` is trained in-process on windows of a concatenated grammar stream, then
sampled with ``ethos_meds._generation.Sampler`` with an 8-token window, a 2-token static context and a 50-token
budget: every sample slides the window ~40 times (the context must survive every slide). Greedy decoding must
be fully grammar-valid, sampling almost always valid, and the permuted grammar must reject the output.
"""

from __future__ import annotations

import random

import torch as th
from ethos.model import GPT2LMNoBiasModel
from ethos.vocabulary import Vocabulary
from transformers import GPT2Config

from ethos_meds._generation import Prompt, Sampler

from ._grammar import ALT_PROGRAMS, GrammarFSM, sample_sequence

CONTEXT = [18, 19]  # two "static" tokens that must stay at the window's start
N_POSITIONS = 10


def _model() -> GPT2LMNoBiasModel:
    th.manual_seed(0)
    rng = random.Random(0)
    stream = [t for _ in range(400) for t in sample_sequence(rng, 40)]
    config = GPT2Config(vocab_size=32, n_positions=N_POSITIONS, n_embd=64, n_layer=2, n_head=4, bias=False,
                        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, activation_function="gelu")
    model = GPT2LMNoBiasModel(config)
    optimizer = th.optim.AdamW(model.parameters(), lr=3e-3)
    window = N_POSITIONS - len(CONTEXT)
    data = th.tensor(stream)
    for _ in range(700):
        starts = th.randint(0, len(data) - window - 1, (32,))
        timeline = th.stack([data[s : s + window + 1] for s in starts])
        x = th.cat([th.tensor(CONTEXT).repeat(32, 1), timeline[:, :-1]], dim=1)
        y = th.cat([th.full((32, len(CONTEXT)), -100), timeline[:, 1:]], dim=1)
        loss = model(x, labels=y).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def _sampler(model, do_sample: bool) -> Sampler:
    vocab = Vocabulary([str(i) for i in range(20)])
    return Sampler(model, vocab, n_positions=N_POSITIONS, temperature=1.0, do_sample=do_sample,
                   max_new_tokens=50, batch_size=5, device="cpu", dtype="float32")


def test_sliding_window_generation_stays_grammar_valid():
    model = _model()
    prompt = Prompt(CONTEXT, [2, 3, 4, 5, 1, 6], None)  # inside program B
    greedy = _sampler(model, do_sample=False).sample(prompt, 3, th.Generator().manual_seed(0))
    for sample in greedy:
        fsm = GrammarFSM()
        fsm.walk(prompt.timeline)
        assert len(sample.tokens) == 50 and fsm.walk(sample.tokens) == 50, sample.tokens
    sampled = _sampler(model, do_sample=True).sample(prompt, 20, th.Generator().manual_seed(1))
    valid = 0
    for sample in sampled:
        fsm = GrammarFSM()
        fsm.walk(prompt.timeline)
        valid += fsm.walk(sample.tokens) == len(sample.tokens)
        assert all(lp <= 0 for lp in sample.logprobs) and len(sample.logprobs) == len(sample.tokens)
    assert valid >= 18, valid
    assert len({tuple(s.tokens) for s in sampled}) > 5, "sampled futures must differ"
    alt = GrammarFSM(programs=ALT_PROGRAMS)
    assert alt.walk([*prompt.timeline, *greedy[0].tokens]) < len(prompt.timeline) + 50


def test_sampling_is_reproducible_per_generator_seed():
    model = _model()
    prompt = Prompt(CONTEXT, [9, 10, 11], None)
    first = _sampler(model, True).sample(prompt, 4, th.Generator().manual_seed(7))
    second = _sampler(model, True).sample(prompt, 4, th.Generator().manual_seed(7))
    assert [s.tokens for s in first] == [s.tokens for s in second]
