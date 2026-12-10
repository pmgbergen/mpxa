"""Drift check of the PorePy reference data of the C++ TPSA tests.

The files in tests/cpp/data/tpsa are written by generate_reference.py from PorePy's
`Tpsa`. This test regenerates them in memory and compares with the committed files, so
that a change in PorePy (or in the generator) that alters the reference is noticed.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pp = pytest.importorskip("porepy")

if not hasattr(pp, "Tpsa"):
    pytest.skip("this PorePy version has no Tpsa", allow_module_level=True)

DATA_DIR = Path(__file__).resolve().parents[2] / "cpp" / "data" / "tpsa"
RTOL = 1e-12
ATOL = 1e-14


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_tpsa_reference", DATA_DIR / "generate_reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tokens(path: Path) -> list[str]:
    """Tokens of a reference file, without the line that names the PorePy version."""
    return path.read_text().split("\n", 1)[1].split()


def _assert_files_close(generated: Path, committed: Path) -> None:
    new, old = _tokens(generated), _tokens(committed)
    assert len(new) == len(old), f"{committed.name}: different number of values"
    for a, b in zip(new, old):
        if a == b:
            continue
        try:
            x, y = float(a), float(b)
        except ValueError:
            pytest.fail(f"{committed.name}: token {a!r} differs from {b!r}")
        assert np.isclose(x, y, rtol=RTOL, atol=ATOL), (
            f"{committed.name}: {a} differs from {b}"
        )


def test_committed_reference_data_is_reproduced(tmp_path):
    generator = _load_generator()
    generator.main(tmp_path)

    generated = sorted(p.name for p in tmp_path.glob("*.txt"))
    committed = sorted(p.name for p in DATA_DIR.glob("*.txt"))
    assert generated == committed

    for name in committed:
        _assert_files_close(tmp_path / name, DATA_DIR / name)
