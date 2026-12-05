import os
import subprocess
import warnings
from pathlib import Path

import pytest

BOOK_V1_DIR = Path(__file__).resolve().parent.parent / "book_v1"
PHYK_FILES = sorted(BOOK_V1_DIR.rglob("*.phyk"))
PHYK_IDS = [
    f.relative_to(BOOK_V1_DIR).with_suffix("").as_posix() for f in PHYK_FILES
]


def run_physika(phyk_file, *flags):
    """Run the physika file with optional flags."""
    # run matplotlib code in non-interactive mode
    env = {**os.environ, "MPLBACKEND": "Agg"}

    result = subprocess.run(
        ["physika", str(phyk_file), *flags],
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, (
        f"physika exited with {result.returncode} for {phyk_file}\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}")
    return result


@pytest.mark.parametrize("phyk_file", PHYK_FILES, ids=PHYK_IDS)
def test_physika_run(phyk_file):
    """
    Run Physika file (physika <filename>.phyk)

    Currently CiC fall backs to HM Type checker,
    here we keep track of CiC messages as warnings.
    """
    result = run_physika(phyk_file)
    output = result.stdout + result.stderr

    if "(CIC:" in output:
        name = phyk_file.relative_to(BOOK_V1_DIR)
        warnings.warn(f"CiC errors in {name}\n{output}")


@pytest.mark.parametrize("phyk_file", PHYK_FILES, ids=PHYK_IDS)
def test_physika_print_ast(phyk_file):
    """Run each file with --print-ast flag."""
    run_physika(phyk_file, "--print-ast")


@pytest.mark.parametrize("phyk_file", PHYK_FILES, ids=PHYK_IDS)
def test_physika_print_code(phyk_file):
    """Run each file with --print-code flag."""
    run_physika(phyk_file, "--print-code")
