"""Task-independent ETHOS trajectory sampling at index prediction times.

Prompting follows ETHOS-ARES's ``InferenceDataset``: a key's prompt is the subject's tokens up to its last
event at or before ``prediction_time`` (interval tokens share their event's time, so a gap token is in the
prompt only with its event), truncated to the last ``n_positions - context_size`` timeline tokens, after the
patient context computed at the window's first token. ``TIMELINE_END`` is never part of a prompt: it marks
where the record ends, which is future information.

Sampling follows ``ethos.inference.inference.spawn_inference_worker``: ``n_samples`` copies of the prompt; at
each step one forward pass over the window, softmax of the last logits divided by the temperature, a
multinomial draw (argmax when ``do_sample`` is false); once the window is full, its oldest timeline token is
dropped while the context stays. Stopping is task independent (agreed deviation from ETHOS's per-task stop
tokens and time limits): ``MEDS_DEATH``, ``TIMELINE_END``, a padded vocabulary id ETHOS cannot decode, or
``max_new_tokens``. Each key draws from its own generator seeded by (seed, subject_id, prediction_time), so
results do not depend on batching or key order.
"""

from __future__ import annotations

import hashlib
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch as th
from ethos.constants import SpecialToken as ST

from ._timeline import SafeTimelineDataset, context_codes

STOP_TOKENS = (str(ST.DEATH), str(ST.TIMELINE_END))


def key_seed(seed: int, subject_id: int, prediction_time_us: int) -> int:
    """A stable 63-bit seed per (run seed, key); independent of row order."""
    digest = hashlib.sha256(f"{seed}:{subject_id}:{prediction_time_us}".encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


@dataclass(frozen=True)
class Prompt:
    context: list[int]
    timeline: list[int]
    last_event_us: int | None  # time of the prompt's last token; None when the subject has no history


class PromptBuilder:
    """Builds ETHOS prompts for arbitrary (subject, prediction time) keys from one tokenized split."""

    def __init__(self, split_dir: Path, n_positions: int):
        self.dataset = SafeTimelineDataset(split_dir, n_positions=n_positions)
        self.vocab = self.dataset.vocab
        self.window = n_positions - self.dataset.context_size
        ids = self.dataset.patient_ids.tolist()
        starts = self.dataset.patient_offsets.tolist()
        total = len(self.dataset.tokens)
        self.ranges = {s: (a, b) for s, a, b in zip(ids, starts, [*starts[1:], total], strict=True)}
        self.end_id = self.vocab.stoi.get(str(ST.TIMELINE_END))
        self.num_quantiles = len(self.vocab.quantile_stokens)

    def __contains__(self, subject_id: int) -> bool:
        return subject_id in self.dataset.static_data

    def build(self, subject_id: int, prediction_time_us: int) -> Prompt:
        static = self.dataset.static_data[subject_id]
        start, stop = self.ranges.get(subject_id, (0, 0))
        tokens = self.dataset.tokens[start:stop] if stop > start else th.empty(0, dtype=th.long)
        times = self.dataset.times[start:stop] if stop > start else th.empty(0, dtype=th.long)
        end = int(th.searchsorted(times, th.tensor(prediction_time_us), right=True)) if len(times) else 0
        while end and int(tokens[end - 1]) == self.end_id:
            end -= 1
        begin = max(0, end - self.window)
        timeline = tokens[begin:end].tolist()
        anchor_time = int(times[begin]) if end > begin else prediction_time_us
        context = self.vocab.encode(context_codes(static, anchor_time, self.num_quantiles))
        return Prompt(context, timeline, int(times[end - 1]) if end else None)


@dataclass(frozen=True)
class Sample:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str


class Sampler:
    """ETHOS's generation loop for one prompt, ``n`` samples at a time."""

    def __init__(self, model, vocab, *, n_positions: int, temperature: float, do_sample: bool,
                 max_new_tokens: int, batch_size: int, device: str, dtype: str):
        self.model, self.vocab = model, vocab
        self.n_positions, self.temperature, self.do_sample = n_positions, temperature, do_sample
        self.max_new_tokens, self.batch_size, self.device = max_new_tokens, batch_size, device
        self.stop_ids = {self.vocab.stoi[t] for t in STOP_TOKENS if t in self.vocab.stoi}
        self.n_vocab = len(vocab)
        cuda = "cuda" in device
        precision = {"float32": th.float32, "bfloat16": th.bfloat16, "float16": th.float16}[dtype]
        self.autocast = th.amp.autocast(device_type="cuda", dtype=precision) if cuda else nullcontext()

    @th.inference_mode()
    def sample(self, prompt: Prompt, n: int, generator: th.Generator) -> list[Sample]:
        samples: list[Sample] = []
        ctx = len(prompt.context)
        for begin in range(0, n, self.batch_size):
            size = min(self.batch_size, n - begin)
            x = th.tensor([prompt.context + prompt.timeline], dtype=th.long, device=self.device).repeat(size, 1)
            alive = list(range(size))
            out_tokens = [[] for _ in range(size)]
            out_logp = [[] for _ in range(size)]
            reasons = ["max_new_tokens"] * size
            for _step in range(self.max_new_tokens):
                with self.autocast:
                    logits = self.model(x).logits[:, -1, :]
                logits = logits.float() / self.temperature
                probs = th.softmax(logits, dim=-1)
                if self.do_sample:
                    nxt = th.multinomial(probs.cpu(), 1, generator=generator).to(x.device)
                else:
                    nxt = probs.argmax(dim=-1, keepdim=True)
                logp = th.log(probs.gather(1, nxt)).view(-1).tolist()
                ids = nxt.view(-1).tolist()
                done = []
                for row, (token, lp) in enumerate(zip(ids, logp, strict=True)):
                    k = alive[row]
                    out_tokens[k].append(token)
                    out_logp[k].append(lp)
                    if token >= self.n_vocab:
                        reasons[k] = "invalid_token"
                        done.append(row)
                    elif token in self.stop_ids:
                        reasons[k] = self.vocab.itos[token]
                        done.append(row)
                if x.size(1) == self.n_positions:  # ETHOS's sliding window: keep the context, drop the oldest
                    x = th.cat((x[:, :ctx], x[:, ctx + 1 :], nxt), dim=1)
                else:
                    x = th.cat((x, nxt), dim=1)
                if done:
                    keep = [r for r in range(len(alive)) if r not in set(done)]
                    if not keep:
                        break
                    x = x[keep]
                    alive = [alive[r] for r in keep]
            samples.extend(Sample(t, lp, r) for t, lp, r in zip(out_tokens, out_logp, reasons, strict=True))
        return samples


def load_model(checkpoint: Path, device: str, compile_model: bool):
    from ethos.utils import load_model_checkpoint

    model, _ = load_model_checkpoint(checkpoint, map_location=device)
    model.to(device).eval()
    return th.compile(model) if compile_model else model


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if th.cuda.is_available() else "cpu"
    return device


def to_us(times: pl.Series) -> list[int]:
    return times.cast(pl.Datetime("us")).cast(pl.Int64).to_list()


def generate(index: pl.DataFrame, builders: dict[str, PromptBuilder], sampler: Sampler, n_samples: int,
             seed: int) -> tuple[list[dict], list[dict]]:
    """Prompts and samples for every key of ``index`` (``subject_id``, ``prediction_time``, ``split``)."""
    prompts, samples = [], []
    for subject_id, prediction_time, split in index.select("subject_id", "prediction_time", "split").iter_rows():
        pt_us = int(np.datetime64(prediction_time, "us").astype(np.int64))
        prompt = builders[split].build(subject_id, pt_us)
        generator = th.Generator().manual_seed(key_seed(seed, subject_id, pt_us))
        prompts.append({"subject_id": subject_id, "prediction_time": prediction_time, "context": prompt.context,
                        "timeline": prompt.timeline, "last_event_us": prompt.last_event_us})
        for k, sample in enumerate(sampler.sample(prompt, n_samples, generator)):
            samples.append({"subject_id": subject_id, "prediction_time": prediction_time, "sample": k,
                            "tokens": sample.tokens, "logprobs": sample.logprobs,
                            "stop_reason": sample.stop_reason})
    return prompts, samples
