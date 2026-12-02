"""Unit tests for codegen"""

from pathlib import Path
import subprocess
import os
import pytest

HEADER = "import torch\nimport torch.nn as nn\nimport torch.optim as optim\n"
BOOK_V1_DIR = Path(__file__).parent.parent / "book_v1"
PHYK_FILES = sorted(BOOK_V1_DIR.rglob("*.phyk"))
PHYK_IDS = [
    f.relative_to(BOOK_V1_DIR).with_suffix("").as_posix() for f in PHYK_FILES
]


@pytest.mark.parametrize("phyk_file", PHYK_FILES, ids=PHYK_IDS)
def test_physika_command(phyk_file):
    """Run each file with --print-ast and --print-code"""
    # run matplotlib code in non-interactive mode
    env = {**os.environ, "MPLBACKEND": "Agg"}

    result = subprocess.run(
        ["physika", str(phyk_file), "--print-ast", "--print-code"],
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, (
        f"physika exited with {result.returncode} for {phyk_file}\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}")
