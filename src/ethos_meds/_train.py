"""Run ETHOS-ARES's own training entry point (``ethos.train.run_training.main``) on prepared data.

Executed as ``python -m ethos_meds._train <seed> <hydra overrides...>`` in a fresh process, as ETHOS runs it
(``ethos_train``; ``torchrun`` for several GPUs). Two adaptations, both no-ops on ETHOS's own data:

- ``TimelineDataset`` is replaced by ``SafeTimelineDataset`` (correct context size without birth or static
  attributes, see ``_timeline.py``);
- ETHOS seeds every run with 42 (``setup_torch(device, dtype, 42 + rank)``); the request seed is added, so seed
  0 reproduces ETHOS exactly.

Three upstream defects are worked around here, neither changing training: ETHOS-ARES's wheel lacks its Hydra
configs (``_ethos_configs/training.yaml`` is a verbatim copy), and its ``estimate_loss`` reads
``model.device``, which ETHOS's own ``GPT2LMNoBiasModel`` lacks outside DDP (single-process runs crash at the
first evaluation), so the model class gets that read-only property. ``estimate_loss`` also never moves its batches
to the model's device (only the training step does), so on a GPU it fails at the first evaluation; its loaders are
wrapped to move each batch, which changes nothing on CPU and leaves the evaluation itself as ETHOS computes it.
"""

from __future__ import annotations

import sys


def main() -> None:
    import ethos.train.run_training as run_training
    from ethos.model import GPT2LMNoBiasModel

    GPT2LMNoBiasModel.device = property(lambda self: next(self.parameters()).device)

    from ._timeline import SafeTimelineDataset

    seed, overrides = int(sys.argv[1]), sys.argv[2:]
    original = run_training.setup_torch
    run_training.TimelineDataset = SafeTimelineDataset
    estimate = run_training.estimate_loss

    def to_device(batches, device):
        for x, y in batches:
            yield (tuple(t.to(device) for t in x) if isinstance(x, tuple) else x.to(device)), y.to(device)

    def estimate_on_device(model, ctx, loaders, eval_iters):
        device = next(model.parameters()).device
        return estimate(model, ctx, [(name, to_device(batches, device)) for name, batches in loaders], eval_iters)

    run_training.estimate_loss = estimate_on_device
    run_training.setup_torch = lambda device, dtype, base=42: original(device, dtype, base + seed)
    from importlib.resources import files

    # ETHOS-ARES's wheel lacks its Hydra configs (see _ethos_configs/training.yaml); supply the verbatim copy.
    sys.argv = ["ethos_train", "--config-dir", str(files("ethos_meds") / "_ethos_configs"), *overrides]
    run_training.main()


if __name__ == "__main__":
    main()
