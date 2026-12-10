"""ETHOS learns a pattern grammar end to end and generates grammar-valid MEDS futures (MEDS-EIC-AR-style).

The grammar dataset goes through the real profile: ETHOS tokenization (grammar codes plus ETHOS's interval
tokens), ETHOS-ARES's training loop and ``infer_trajectories`` (ETHOS's sampling loop with a 60-token budget
over a 32-token window, so samples cross the sliding window; generation batch 3 is deliberately not a
multiple of 8 samples). Checks: greedy continuations are fully grammar-valid; sampled ones are almost all
valid and diverse; ETHOS's time tokens follow the grammar's hourly spacing; decoded MEDS events re-tokenize to
exactly the sampled tokens; and the permuted grammar rejects what the model emits (negative control).
"""

from __future__ import annotations

import polars as pl

from ._grammar import ALT_PROGRAMS, GrammarFSM
from ._meds import CODE_TO_TOKEN, GRAMMAR_INTERVAL, prompt_tokens
from ethos_meds._trajectories import read

from .conftest import read_samples


def _walk(prompt, generated, programs=None):
    """Valid continuation length: grammar codes only, starting from the prompt's FSM state.

    ETHOS ends every training timeline with TIMELINE_END, so the model may stop; that is valid only between
    programs (after a SEP) and only as the last token.
    """
    fsm = GrammarFSM() if programs is None else GrammarFSM(programs=programs)
    assert fsm.walk(prompt) == len(prompt), "every prompt is itself grammar-valid"
    tokens = [CODE_TO_TOKEN[c] for c in generated if c in CODE_TO_TOKEN]
    valid = fsm.walk(tokens)
    if valid == len(tokens) and generated and generated[-1] == "TIMELINE_END" and fsm.state != "BETWEEN":
        valid -= 1  # stopped inside a program
    return valid, len(tokens)


def test_greedy_generation_is_fully_grammar_valid(grammar_data, greedy):
    _, meds, index = grammar_data
    prompts = prompt_tokens(meds, index, "held_out")
    samples = read_samples(greedy)
    assert samples.height == 16 * 8
    assert set(samples["stop_reason"]) <= {"max_new_tokens", "TIMELINE_END"}
    assert (samples["stop_reason"] == "max_new_tokens").mean() > 0.5, "most samples must cross the window"
    for subject_id, codes in samples.select("subject_id", "codes").iter_rows():
        valid, n = _walk(prompts[subject_id], codes)
        assert valid == n, (subject_id, codes)


def test_sampled_generation_is_grammar_valid_and_diverse(grammar_data, sampled):
    _, meds, index = grammar_data
    prompts = prompt_tokens(meds, index, "held_out")
    samples = read_samples(sampled)
    walks = [_walk(prompts[s], c) for s, c in samples.select("subject_id", "codes").iter_rows()]
    fully_valid = sum(v == n for v, n in walks) / len(walks)
    assert fully_valid >= 0.9, fully_valid
    distinct = samples.group_by("subject_id").agg(pl.col("codes").n_unique().alias("n"))["n"]
    assert distinct.mean() > 2, "sampling at temperature 1 must give different futures for one prompt"


def _hourly(codes) -> bool:
    """Exactly one 45m-1h15m token between consecutive grammar events, as ETHOS tokenizes hourly events."""
    events = [c for c in codes if c != GRAMMAR_INTERVAL]
    gaps = "".join("e" if c in CODE_TO_TOKEN else "i" for c in codes if c != "TIMELINE_END")
    return "ee" not in gaps.lstrip("i") and "ii" not in gaps and set(events) - set(CODE_TO_TOKEN) <= {"TIMELINE_END"}


def test_generated_time_tokens_follow_the_grammar_spacing(sampled):
    samples = read_samples(sampled)
    codes = samples["codes"].to_list()
    for sample in codes:
        assert "TIMELINE_END" not in sample[:-1], "TIMELINE_END only ends a sample"
    assert sum(map(_hourly, codes)) / len(codes) >= 0.95


def test_decoded_events_retokenize_to_the_generated_tokens(sampled):
    """Every well-formed sample re-tokenizes exactly; each that does not is flagged as ill-formed.

    A stream ETHOS's tokenizer cannot produce (e.g. two interval tokens in a row, which ETHOS never emits for
    one gap) cannot be reproduced by any decoding; decoding must flag it rather than hide it.
    """
    samples = read_samples(sampled)
    flagged = (pl.col("unmatched_tokens") > 0) | (pl.col("irregular_interval_runs") > 0)
    well_formed = samples.filter(~flagged)
    assert well_formed.height >= 0.9 * samples.height
    assert well_formed["retokenization_invariant"].all(), well_formed.filter(~pl.col("retokenization_invariant"))
    assert samples.filter(~pl.col("retokenization_invariant") & ~flagged).is_empty()
    events = read(sampled, "events").join(
        well_formed.select("subject_id", "sample"), on=["subject_id", "sample"]
    )
    gaps = events.sort("subject_id", "sample", "time").group_by("subject_id", "sample").agg(
        pl.col("time").diff().drop_nulls().alias("gaps")
    ).explode("gaps")["gaps"]
    minutes = gaps.dt.total_minutes()
    # Consecutive events with no interval token between them (allowed: see the >= 95% spacing test) share a time;
    # every other gap decodes inside ETHOS's 45m-1h15m interval. Exact re-tokenization is asserted above.
    spaced = (minutes == 0) | ((minutes >= 45) & (minutes < 75))
    assert spaced.all(), minutes.filter(~spaced).to_list()


def test_alternative_grammar_rejects_the_trained_model(grammar_data, greedy):
    """Negative control: the same tokens in a different order are not what the model learned."""
    _, meds, index = grammar_data
    prompts = prompt_tokens(meds, index, "held_out")
    samples = read_samples(greedy)
    rejected = 0
    for subject_id, codes in samples.select("subject_id", "codes").iter_rows():
        alt = GrammarFSM(programs=ALT_PROGRAMS)
        if alt.walk(prompts[subject_id]) < len(prompts[subject_id]):
            rejected += 1
            continue
        valid, n = _walk(prompts[subject_id], codes, ALT_PROGRAMS)
        rejected += valid < n
    assert rejected == samples.height
