"""Run ETHOS-ARES's own training entry point (``ethos.train.run_training.main``) on prepared data.

Executed as ``python -m ethos_meds._train <seed> <hydra overrides...>`` in a fresh process, as ETHOS runs it
(``ethos_train``; ``torchrun`` for several GPUs). Two adaptations, both no-ops on ETHOS's own data:

- ``TimelineDataset`` is replaced by ``SafeTimelineDataset`` (correct context size without birth or static
  attributes, see ``_timeline.py``);
- ETHOS seeds every run with 42 (``setup_torch(device, dtype, 42 + rank)``); the request seed is added, so seed
  0 reproduces ETHOS exactly.

Two upstream defects are worked around here, neither changing training: ETHOS-ARES's wheel lacks its Hydra
configs (``_ethos_configs/training.yaml`` is a verbatim copy), and its ``estimate_loss`` reads
``model.device``, which ETHOS's own ``GPT2LMNoBiasModel`` lacks outside DDP (single-process runs crash at the
first evaluation), so the model class gets that read-only property.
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
    run_training.setup_torch = lambda device, dtype, base=42: original(device, dtype, base + seed)
    from importlib.resources import files

    # ETHOS-ARES's wheel lacks its Hydra configs (see _ethos_configs/training.yaml); supply the verbatim copy.
    sys.argv = ["ethos_train", "--config-dir", str(files("ethos_meds") / "_ethos_configs"), *overrides]
    run_training.main()


if __name__ == "__main__":
    main()
