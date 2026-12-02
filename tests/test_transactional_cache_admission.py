"""Targeted transactional tests for Phase 3 DynamicCache admission.

Runs directly without pytest:

    .venv\\Scripts\\python.exe tests\\test_transactional_cache_admission.py
"""

from __future__ import annotations

import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import continuous_batching_phase3_admission as phase3  # noqa: E402


@dataclass
class CacheSnapshot:
    key_references: list[torch.Tensor]
    value_references: list[torch.Tensor]
    key_copies: list[torch.Tensor]
    value_copies: list[torch.Tensor]
    key_shapes: list[tuple[int, ...]]
    value_shapes: list[tuple[int, ...]]


@dataclass
class MetadataFixture:
    request_ids: list[int]
    attention_mask: torch.Tensor
    logical_positions: torch.Tensor
    pending_tokens: torch.Tensor


@dataclass
class MetadataSnapshot:
    request_ids_reference: list[int]
    request_ids_copy: list[int]
    attention_mask_reference: torch.Tensor
    attention_mask_copy: torch.Tensor
    logical_positions_reference: torch.Tensor
    logical_positions_copy: torch.Tensor
    pending_tokens_reference: torch.Tensor
    pending_tokens_copy: torch.Tensor


def make_cache(
    *,
    batch_size: int,
    sequence_length: int,
    layer_count: int = 4,
    kv_heads: int = 2,
    head_dim: int = 4,
    dtype: torch.dtype = torch.float32,
) -> DynamicCache:
    layer_data = []
    elements = batch_size * kv_heads * sequence_length * head_dim
    for layer_index in range(layer_count):
        keys = torch.arange(elements, dtype=dtype).reshape(
            batch_size, kv_heads, sequence_length, head_dim
        )
        values = (keys + 1000 + layer_index).clone()
        keys = keys + layer_index * 100
        layer_data.append((keys, values))
    return DynamicCache(ddp_cache_data=layer_data)


def snapshot_cache(cache: DynamicCache) -> CacheSnapshot:
    key_references = []
    value_references = []
    key_copies = []
    value_copies = []
    key_shapes = []
    value_shapes = []
    for layer in cache.layers:
        if layer.keys is None or layer.values is None:
            raise AssertionError("Test fixture cache layer is uninitialized")
        key_references.append(layer.keys)
        value_references.append(layer.values)
        key_copies.append(layer.keys.clone())
        value_copies.append(layer.values.clone())
        key_shapes.append(tuple(layer.keys.shape))
        value_shapes.append(tuple(layer.values.shape))
    return CacheSnapshot(
        key_references=key_references,
        value_references=value_references,
        key_copies=key_copies,
        value_copies=value_copies,
        key_shapes=key_shapes,
        value_shapes=value_shapes,
    )


def assert_cache_unchanged(
    cache: DynamicCache,
    snapshot: CacheSnapshot,
) -> None:
    assert len(cache.layers) == len(snapshot.key_references)
    for layer_index, layer in enumerate(cache.layers):
        assert layer.keys is snapshot.key_references[layer_index], (
            f"Layer {layer_index} key tensor identity changed"
        )
        assert layer.values is snapshot.value_references[layer_index], (
            f"Layer {layer_index} value tensor identity changed"
        )
        assert tuple(layer.keys.shape) == snapshot.key_shapes[layer_index]
        assert tuple(layer.values.shape) == snapshot.value_shapes[layer_index]
        assert torch.equal(layer.keys, snapshot.key_copies[layer_index])
        assert torch.equal(layer.values, snapshot.value_copies[layer_index])


def make_metadata_fixture(batch_size: int, sequence_length: int) -> MetadataFixture:
    return MetadataFixture(
        request_ids=list(range(batch_size)),
        attention_mask=torch.ones(
            (batch_size, sequence_length), dtype=torch.long
        ),
        logical_positions=torch.full(
            (batch_size,), sequence_length, dtype=torch.long
        ),
        pending_tokens=torch.arange(batch_size, dtype=torch.long),
    )


def snapshot_metadata(metadata: MetadataFixture) -> MetadataSnapshot:
    return MetadataSnapshot(
        request_ids_reference=metadata.request_ids,
        request_ids_copy=metadata.request_ids.copy(),
        attention_mask_reference=metadata.attention_mask,
        attention_mask_copy=metadata.attention_mask.clone(),
        logical_positions_reference=metadata.logical_positions,
        logical_positions_copy=metadata.logical_positions.clone(),
        pending_tokens_reference=metadata.pending_tokens,
        pending_tokens_copy=metadata.pending_tokens.clone(),
    )


def assert_metadata_unchanged(
    metadata: MetadataFixture,
    snapshot: MetadataSnapshot,
) -> None:
    assert metadata.request_ids is snapshot.request_ids_reference
    assert metadata.request_ids == snapshot.request_ids_copy
    assert metadata.attention_mask is snapshot.attention_mask_reference
    assert torch.equal(metadata.attention_mask, snapshot.attention_mask_copy)
    assert metadata.logical_positions is snapshot.logical_positions_reference
    assert torch.equal(
        metadata.logical_positions, snapshot.logical_positions_copy
    )
    assert metadata.pending_tokens is snapshot.pending_tokens_reference
    assert torch.equal(metadata.pending_tokens, snapshot.pending_tokens_copy)


def expect_rejection_without_mutation(
    operation: Callable[[], object],
    active_cache: DynamicCache,
    metadata: MetadataFixture,
    expected_exceptions: tuple[type[BaseException], ...] = (
        TypeError,
        ValueError,
        RuntimeError,
    ),
) -> BaseException:
    cache_before = snapshot_cache(active_cache)
    metadata_before = snapshot_metadata(metadata)
    try:
        operation()
    except expected_exceptions as exc:
        assert_cache_unchanged(active_cache, cache_before)
        assert_metadata_unchanged(metadata, metadata_before)
        return exc
    raise AssertionError("Admission unexpectedly succeeded")


def assert_all_layers_shape(
    cache: DynamicCache,
    *,
    batch_size: int,
    sequence_length: int,
) -> None:
    for layer_index, layer in enumerate(cache.layers):
        assert layer.keys is not None and layer.values is not None
        assert layer.keys.shape[0] == batch_size, layer_index
        assert layer.values.shape[0] == batch_size, layer_index
        assert layer.keys.shape[2] == sequence_length, layer_index
        assert layer.values.shape[2] == sequence_length, layer_index


def test_synthetic_successful_admission() -> None:
    active = make_cache(batch_size=2, sequence_length=10)
    waiting = make_cache(batch_size=1, sequence_length=7)
    prefix, aligned_shape = phase3.merge_left_padded_waiting_cache(
        active,
        waiting,
        max_batch_capacity=3,
    )
    assert prefix == 3
    assert aligned_shape == (1, 2, 10, 4)
    assert_all_layers_shape(active, batch_size=3, sequence_length=10)


def test_admission_at_full_capacity_is_transactional() -> None:
    active = make_cache(batch_size=3, sequence_length=10)
    waiting = make_cache(batch_size=1, sequence_length=8)
    metadata = make_metadata_fixture(3, 10)
    error = expect_rejection_without_mutation(
        lambda: phase3.merge_left_padded_waiting_cache(
            active,
            waiting,
            max_batch_capacity=3,
        ),
        active,
        metadata,
    )
    assert "capacity" in str(error).lower()


def test_late_layer_incompatibility_is_transactional() -> None:
    active = make_cache(batch_size=2, sequence_length=10, layer_count=4)
    waiting = make_cache(batch_size=1, sequence_length=8, layer_count=4)
    late_layer = waiting.layers[-1]
    late_layer.keys = torch.zeros((1, 3, 8, 4))
    late_layer.values = torch.zeros((1, 3, 8, 4))
    metadata = make_metadata_fixture(2, 10)
    error = expect_rejection_without_mutation(
        lambda: phase3.merge_left_padded_waiting_cache(
            active,
            waiting,
            max_batch_capacity=3,
        ),
        active,
        metadata,
    )
    assert "kv-head mismatch" in str(error).lower()


def test_dtype_mismatch_is_transactional() -> None:
    active = make_cache(batch_size=2, sequence_length=10)
    waiting = make_cache(
        batch_size=1,
        sequence_length=8,
        dtype=torch.float64,
    )
    metadata = make_metadata_fixture(2, 10)
    error = expect_rejection_without_mutation(
        lambda: phase3.merge_left_padded_waiting_cache(
            active,
            waiting,
            max_batch_capacity=3,
        ),
        active,
        metadata,
    )
    assert "dtype mismatch" in str(error).lower()


def test_shape_mismatch_is_transactional() -> None:
    active = make_cache(batch_size=2, sequence_length=10, head_dim=4)
    waiting = make_cache(batch_size=1, sequence_length=8, head_dim=5)
    metadata = make_metadata_fixture(2, 10)
    error = expect_rejection_without_mutation(
        lambda: phase3.merge_left_padded_waiting_cache(
            active,
            waiting,
            max_batch_capacity=3,
        ),
        active,
        metadata,
    )
    assert "head-dimension mismatch" in str(error).lower()


def test_meta_device_mismatch_is_transactional() -> None:
    active = make_cache(batch_size=2, sequence_length=10)
    waiting = make_cache(batch_size=1, sequence_length=8)
    for layer in waiting.layers:
        assert layer.keys is not None and layer.values is not None
        layer.keys = torch.empty(
            tuple(layer.keys.shape),
            dtype=layer.keys.dtype,
            device="meta",
        )
        layer.values = torch.empty(
            tuple(layer.values.shape),
            dtype=layer.values.dtype,
            device="meta",
        )
    metadata = make_metadata_fixture(2, 10)
    error = expect_rejection_without_mutation(
        lambda: phase3.merge_left_padded_waiting_cache(
            active,
            waiting,
            max_batch_capacity=3,
        ),
        active,
        metadata,
    )
    assert "device mismatch" in str(error).lower()


def test_longer_waiting_cache_is_transactional() -> None:
    active = make_cache(batch_size=2, sequence_length=8)
    waiting = make_cache(batch_size=1, sequence_length=10)
    metadata = make_metadata_fixture(2, 8)
    error = expect_rejection_without_mutation(
        lambda: phase3.merge_left_padded_waiting_cache(
            active,
            waiting,
            max_batch_capacity=3,
        ),
        active,
        metadata,
    )
    assert "cannot be longer" in str(error).lower()


def test_preparation_failure_is_transactional() -> None:
    active = make_cache(batch_size=2, sequence_length=10, layer_count=4)
    waiting = make_cache(batch_size=1, sequence_length=8, layer_count=4)
    metadata = make_metadata_fixture(2, 10)

    original_cat = phase3.torch.cat
    call_count = 0

    def failing_cat(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 5:
            raise RuntimeError("injected torch.cat failure on later layer")
        return original_cat(*args, **kwargs)

    def operation():
        phase3.torch.cat = failing_cat
        try:
            return phase3.merge_left_padded_waiting_cache(
                active,
                waiting,
                max_batch_capacity=3,
            )
        finally:
            phase3.torch.cat = original_cat

    error = expect_rejection_without_mutation(operation, active, metadata)
    assert "injected torch.cat failure" in str(error)
    assert call_count == 5


def test_repeated_successful_admissions() -> None:
    active = make_cache(batch_size=1, sequence_length=10)
    first_waiting = make_cache(batch_size=1, sequence_length=8)
    second_waiting = make_cache(batch_size=1, sequence_length=6)
    original_first_row = [
        (layer.keys[0].clone(), layer.values[0].clone())
        for layer in active.layers
    ]

    phase3.merge_left_padded_waiting_cache(
        active,
        first_waiting,
        max_batch_capacity=3,
    )
    assert_all_layers_shape(active, batch_size=2, sequence_length=10)

    first_two_rows = [
        (layer.keys[:2].clone(), layer.values[:2].clone())
        for layer in active.layers
    ]
    phase3.merge_left_padded_waiting_cache(
        active,
        second_waiting,
        max_batch_capacity=3,
    )
    assert_all_layers_shape(active, batch_size=3, sequence_length=10)

    for layer_index, layer in enumerate(active.layers):
        assert torch.equal(layer.keys[0], original_first_row[layer_index][0])
        assert torch.equal(layer.values[0], original_first_row[layer_index][1])
        assert torch.equal(layer.keys[:2], first_two_rows[layer_index][0])
        assert torch.equal(layer.values[:2], first_two_rows[layer_index][1])


def test_existing_phase3_token_parity() -> None:
    tokenizer, model = phase3.load_tokenizer_and_model()
    token_lists, all_inputs = phase3.tokenize_prompts(tokenizer)
    initial_inputs = phase3.prepare_rows(
        tokenizer,
        token_lists,
        phase3.INITIAL_REQUEST_IDS,
    )
    waiting_inputs = phase3.prepare_rows(
        tokenizer,
        token_lists,
        (phase3.WAITING_REQUEST_ID,),
    )
    reference_ids, _ = phase3.run_reference_generate(
        model,
        all_inputs,
        phase3.fixed_generation_config(tokenizer),
    )
    result = phase3.run_admission_decode(
        model,
        initial_inputs,
        waiting_inputs,
    )
    assert result.initial_prefill_passes == 1
    assert result.waiting_prefill_passes == 1
    assert result.survivor_cache_retained_after_removal
    assert result.survivor_cache_retained_after_admission
    assert result.waiting_cache_retained_after_admission
    for request_id in phase3.EXPECTED_COMPLETED_IDS:
        actual = torch.tensor(
            result.completed_token_ids[request_id],
            dtype=torch.long,
            device=reference_ids.device,
        )
        assert torch.equal(actual, reference_ids[request_id])


TESTS = (
    test_synthetic_successful_admission,
    test_admission_at_full_capacity_is_transactional,
    test_late_layer_incompatibility_is_transactional,
    test_dtype_mismatch_is_transactional,
    test_shape_mismatch_is_transactional,
    test_meta_device_mismatch_is_transactional,
    test_longer_waiting_cache_is_transactional,
    test_preparation_failure_is_transactional,
    test_repeated_successful_admissions,
    test_existing_phase3_token_parity,
)


def main() -> None:
    failures: list[tuple[str, BaseException]] = []
    for test in TESTS:
        try:
            test()
        except BaseException as exc:
            failures.append((test.__name__, exc))
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        else:
            print(f"PASS {test.__name__}")

    print(f"\n{len(TESTS) - len(failures)}/{len(TESTS)} tests passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
