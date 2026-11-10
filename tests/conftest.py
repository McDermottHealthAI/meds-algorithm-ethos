"""Connect this algorithm to the shared acceptance suite."""

import os

# Test-scale ETHOS models are overhead-bound: one CPU thread is faster than many and keeps runs reproducible.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path

import pytest

from meds_algorithm.conformance.cases import AlgorithmCase
from ethos_meds.ethos_meds import STUB_PROFILES, create_repository
from ethos_meds.config import ETHOSConfig

from .e2e import fitted_codes, prepare_meds_dev_run, run_e2e
from .fixtures import TINY


@pytest.fixture(scope="session")
def algorithm_case():
    return AlgorithmCase(
        root=Path(__file__).resolve().parents[1],
        name="ethos_meds",
        create_repository=create_repository,
        # ETHOS-ARES's defaults, the CPU test model and the packaged MEDS-DEV demo configuration.
        configurations=(ETHOSConfig(), ETHOSConfig(**TINY), ETHOSConfig(capacity=0.5, tokenization_file=None)),
        stub_profiles=STUB_PROFILES,
        run_e2e=run_e2e,
        fitted_codes=fitted_codes,
        prepare_meds_dev_run=prepare_meds_dev_run,
    )


@pytest.fixture(scope="session", params=create_repository().profiles)
def profile(request):
    return request.param
