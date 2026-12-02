"""Metadata save smoke test — no model load or generation."""

from __future__ import annotations

import json
from pathlib import Path


def _batch_scaling_module():
    import batch_scaling_benchmark as bsb

    return bsb


def test_save_benchmark_metadata_writes_expected_fields(tmp_path, monkeypatch) -> None:
    bsb = _batch_scaling_module()
    out = tmp_path / "batch_scaling_metadata.json"
    monkeypatch.setattr(bsb, "BENCHMARK_METADATA_PATH", out)

    bsb.save_benchmark_metadata()

    assert out.is_file()
    metadata = json.loads(out.read_text(encoding="utf-8"))
    assert metadata["torch_threads"] == 1

    exp = metadata["experiment_config"]
    assert exp["experiment"] == "batch_size_scaling"
    assert exp["batch_sizes"] == [1, 2, 4]
    assert exp["num_threads"] == 1
    assert exp["warmup_iterations_per_batch_size"] == 2
    assert exp["measured_trials"] == 5


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    bsb = _batch_scaling_module()
    out = root / "results" / "batch_scaling_metadata.json"
    bsb.BENCHMARK_METADATA_PATH = out
    bsb.save_benchmark_metadata()

    metadata = json.loads(out.read_text(encoding="utf-8"))
    checks = [
        metadata.get("torch_threads") == 1,
        metadata.get("experiment_config", {}).get("experiment") == "batch_size_scaling",
        metadata.get("experiment_config", {}).get("batch_sizes") == [1, 2, 4],
        metadata.get("experiment_config", {}).get("num_threads") == 1,
        metadata.get("experiment_config", {}).get("warmup_iterations_per_batch_size") == 2,
        metadata.get("experiment_config", {}).get("measured_trials") == 5,
    ]
    if not all(checks):
        print("Verification failed:", json.dumps(metadata, indent=2))
        sys.exit(1)
    print("All metadata checks passed.")
    print(f"Wrote {out.resolve()}")