"""Run with the installed wheel's Python using -I; no source checkout on sys.path.

This checks packaging, not scientific correctness. Extend for required algorithm resources.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

from ethos_meds import ETHOS, ETHOSConfig
from ethos_meds.ethos_meds import create_repository


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orchestration", action="store_true")
    args = parser.parse_args()
    assert ETHOS.__module__.startswith("ethos_meds.")
    assert ETHOSConfig.__module__.startswith("ethos_meds.")
    repository = create_repository()
    resources = files("ethos_meds") / "resources"
    assert (resources / "runs" / "run.yaml").is_file()
    for profile in repository.profiles:
        assert (resources / "algorithms" / profile / "model.yaml").is_file()
    package = files("ethos_meds")
    for resource in ("_specs/generic.yaml", "_specs/mimic_iv.yaml", "_specs/mimic_iv_predicates.yaml",
                     "_configs/mimic_iv.yaml", "_configs/meds_dev_demo_True.yaml", "_configs/meds_dev_demo_False.yaml",
                     "_ethos_configs/training.yaml", "_aces_env/pyproject.toml", "_aces_env/uv.lock",
                     "_aces_env/_aces_worker.py"):
        assert (package / resource).is_file(), resource
    # ETHOS-ARES is bundled from the pinned submodule: its code-mapping tables ship, its patient-level MIMIC-IV
    # file (PhysioNet credentialed data) never does.
    maps = files("ethos") / "tokenize" / "maps"
    assert Path(str(files("ethos"))).parent == Path(str(package)).parent, "ethos must come from this wheel"
    assert (maps / "icd10cm-order-Jan-2021.csv.gz").is_file() and (maps / "mimic_drug_to_atc.csv.gz").is_file()
    assert not (maps / "mimic-iv_derived.csv.gz").is_file(), "patient-level MIMIC-IV data must not be distributed"
    config = ETHOSConfig.from_file(str(package / "_configs" / "mimic_iv.yaml"))
    assert config.tokenization_file.is_file() and config.additional_predicates_file.is_file()
    executable = Path(sys.executable).parent / ("ethos-meds" + (".exe" if sys.platform == "win32" else ""))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result = subprocess.run([str(executable), "profiles"], cwd=root, check=True, text=True, capture_output=True)
        assert result.stdout.splitlines() == list(repository.profiles)
        for profile in repository.profiles:
            result = subprocess.run([str(executable), "commands", "--profile", profile], cwd=root, check=True, text=True, capture_output=True)
            assert result.stdout.splitlines() == list(repository.profile_commands(profile))
        if args.orchestration:
            # A preprocessing-only dry run requires no fitted artifacts or task-specific labels.
            # Algorithms with mandatory configuration fields should add representative overrides here.
            (root / "inputs").mkdir()
            (root / "predicates.yaml").write_text("predicates: {}\n", encoding="utf-8")
            result = subprocess.run(
                [str(executable), "run", "--dry-run", f"profile={next(iter(repository.profiles))}",
                 "stages=[preprocess_data]", f"output_dir={root / 'planned'}",
                 f"inputs.meds_dir={root / 'inputs'}", f"inputs.predicates_file={root / 'predicates.yaml'}"],
                cwd=root, check=True, text=True, capture_output=True,
            )
            plan = json.loads(result.stdout)
            assert [stage["name"] for stage in plan["stages"]] == ["preprocess_data"]
            assert not (root / "planned").exists()
    print("Installed imports, commands, packaged resources and requested dry-run checks passed.")


if __name__ == "__main__":
    main()
