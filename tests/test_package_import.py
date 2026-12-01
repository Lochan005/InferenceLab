"""Smoke test that the package is importable (no model or GPU required)."""

import inferencelab


def test_version_is_set() -> None:
    assert inferencelab.__version__
