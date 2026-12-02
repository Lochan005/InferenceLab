"""Phase 3.8 successive request-admission correctness tests.

Run directly:

    .venv\\Scripts\\python.exe tests\\test_successive_request_admissions.py
"""

from __future__ import annotations

import ctypes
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

import continuous_batching_phase3_5_lifecycle as lifecycle  # noqa: E402


def make_cache(
    *,
    batch_size: int,
    sequence_length: int,
    layers: int = 4,
    kv_heads: int = 2,
    head_dim: int = 4,
) -> DynamicCache:
    data = []
    elements = batch_size * kv_heads * sequence_length * head_dim
    for layer_index in range(layers):
        keys = torch.arange(elements, dtype=torch.float32).reshape(
            batch_size, kv_heads, sequence_length, head_dim
        )
        keys = keys + layer_index * 1000
        values = keys + 100
        data.append((keys, values))
    return DynamicCache(ddp_cache_data=data)


def active_request(request_id: str, logical_position: int) -> lifecycle.RequestState:
    request = lifecycle.RequestState(
        request_id=request_id,
        prompt=f"prompt-{request_id}",
        prompt_token_ids=(10, 11, 12),
        max_new_tokens=20,
        eos_token_ids=(2,),
    )
    request.logical_next_position = logical_position
    request.record_selected_token(100)
    return request


@dataclass
class RequestSnapshot:
    prompt: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    eos_token_ids: tuple[int, ...]
    generated_reference: list[int]
    generated_copy: list[int]
    completion_reason: lifecycle.CompletionReason | None
    logical_next_position: int | None
    pending_token: int | None


def snapshot_request(request: lifecycle.RequestState) -> RequestSnapshot:
    return RequestSnapshot(
        prompt=request.prompt,
        prompt_token_ids=request.prompt_token_ids,
        max_new_tokens=request.max_new_tokens,
        eos_token_ids=request.eos_token_ids,
        generated_reference=request.generated_token_ids,
        generated_copy=request.generated_token_ids.copy(),
        completion_reason=request.completion_reason,
        logical_next_position=request.logical_next_position,
        pending_token=request.pending_token,
    )


def assert_request_unchanged(
    request: lifecycle.RequestState,
    snapshot: RequestSnapshot,
) -> None:
    assert request.prompt == snapshot.prompt
    assert request.prompt_token_ids == snapshot.prompt_token_ids
    assert request.max_new_tokens == snapshot.max_new_tokens
    assert request.eos_token_ids == snapshot.eos_token_ids
    assert request.generated_token_ids is snapshot.generated_reference
    assert request.generated_token_ids == snapshot.generated_copy
    assert request.completion_reason == snapshot.completion_reason
    assert request.logical_next_position == snapshot.logical_next_position
    assert request.pending_token == snapshot.pending_token


@dataclass
class BatchSnapshot:
    requests_reference: list[lifecycle.RequestState]
    requests_copy: list[lifecycle.RequestState]
    mask_reference: torch.Tensor
    mask_copy: torch.Tensor
    key_references: list[torch.Tensor]
    value_references: list[torch.Tensor]
    key_copies: list[torch.Tensor]
    value_copies: list[torch.Tensor]


def snapshot_batch(batch: lifecycle.ActiveBatch) -> BatchSnapshot:
    assert batch.cache is not None and batch.attention_mask is not None
    return BatchSnapshot(
        requests_reference=batch.requests,
        requests_copy=batch.requests.copy(),
        mask_reference=batch.attention_mask,
        mask_copy=batch.attention_mask.clone(),
        key_references=[layer.keys for layer in batch.cache.layers],
        value_references=[layer.values for layer in batch.cache.layers],
        key_copies=[layer.keys.clone() for layer in batch.cache.layers],
        value_copies=[layer.values.clone() for layer in batch.cache.layers],
    )


def snapshot_completed(
    completed: dict[str, lifecycle.RequestState],
) -> tuple[dict[str, lifecycle.RequestState], list[str]]:
    return dict(completed), list(completed.keys())


def assert_completed_unchanged(
    completed: dict[str, lifecycle.RequestState],
    snapshot: dict[str, lifecycle.RequestState],
    key_order: list[str],
) -> None:
    assert completed == snapshot
    assert list(completed.keys()) == key_order


def snapshot_survivor_runtime(
    batch: lifecycle.ActiveBatch,
) -> dict[str, RequestSnapshot]:
    return {
        request.request_id: snapshot_request(request)
        for request in batch.requests
    }


def assert_survivors_unchanged(
    batch: lifecycle.ActiveBatch,
    survivors_before: dict[str, RequestSnapshot],
) -> None:
    for request in batch.requests:
        if request.request_id in survivors_before:
            assert_request_unchanged(
                request, survivors_before[request.request_id]
            )


def snapshot_cache_rows(batch: lifecycle.ActiveBatch) -> dict[str, list[tuple[torch.Tensor, torch.Tensor]]]:
    assert batch.cache is not None
    rows: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for row, request in enumerate(batch.requests):
        rows[request.request_id] = [
            (layer.keys[row].clone(), layer.values[row].clone())
            for layer in batch.cache.layers
        ]
    return rows


def assert_survivor_cache_rows_unchanged(
    batch: lifecycle.ActiveBatch,
    survivors_before: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
) -> None:
    assert batch.cache is not None
    for row, request in enumerate(batch.requests):
        if request.request_id not in survivors_before:
            continue
        for layer_index, layer in enumerate(batch.cache.layers):
            expected_keys, expected_values = survivors_before[request.request_id][layer_index]
            assert torch.equal(layer.keys[row], expected_keys)
            assert torch.equal(layer.values[row], expected_values)


def assert_batch_alignment(batch: lifecycle.ActiveBatch) -> None:
    assert batch.cache is not None and batch.attention_mask is not None
    request_count = len(batch.requests)
    assert lifecycle._cache_batch_size(batch.cache) == request_count
    assert batch.attention_mask.shape[0] == request_count
    assert batch.attention_mask.shape[1] == batch.cache.get_seq_length()
    lifecycle.validate_active_batch(batch)


def assert_batch_unchanged(
    batch: lifecycle.ActiveBatch,
    snapshot: BatchSnapshot,
) -> None:
    assert batch.cache is not None
    assert batch.requests is snapshot.requests_reference
    assert batch.requests == snapshot.requests_copy
    assert batch.attention_mask is snapshot.mask_reference
    assert torch.equal(batch.attention_mask, snapshot.mask_copy)
    for index, layer in enumerate(batch.cache.layers):
        assert layer.keys is snapshot.key_references[index]
        assert layer.values is snapshot.value_references[index]
        assert torch.equal(layer.keys, snapshot.key_copies[index])
        assert torch.equal(layer.values, snapshot.value_copies[index])


def synthetic_batch(
    *,
    batch_size: int,
    sequence_length: int,
) -> lifecycle.ActiveBatch:
    return lifecycle.ActiveBatch(
        requests=[
            active_request(f"active-{index}", sequence_length)
            for index in range(batch_size)
        ],
        cache=make_cache(
            batch_size=batch_size,
            sequence_length=sequence_length,
        ),
        attention_mask=torch.ones(
            (batch_size, sequence_length), dtype=torch.long
        ),
    )


def pristine_waiting(
    request_id: str,
    *,
    prompt_length: int,
    max_new_tokens: int = 5,
) -> lifecycle.RequestState:
    return lifecycle.RequestState(
        request_id=request_id,
        prompt=f"waiting-{request_id}",
        prompt_token_ids=tuple(range(10, 10 + prompt_length)),
        max_new_tokens=max_new_tokens,
        eos_token_ids=(2,),
    )


def fake_prefill(
    *,
    sequence_length: int,
    first_token: int = 77,
    mutate_cache: Callable[[DynamicCache], None] | None = None,
):
    def implementation(model, request: lifecycle.RequestState):
        cache = make_cache(batch_size=1, sequence_length=sequence_length)
        if mutate_cache is not None:
            mutate_cache(cache)
        request.logical_next_position = sequence_length
        request.record_selected_token(first_token)
        return lifecycle.ActiveBatch(
            requests=[request],
            cache=cache,
            attention_mask=torch.ones((1, sequence_length), dtype=torch.long),
        )

    return implementation


def test_capacity_and_deferral_preserve_original_request() -> None:
    batch = synthetic_batch(batch_size=2, sequence_length=8)
    completed: dict[str, lifecycle.RequestState] = {}

    capacity_waiting = pristine_waiting("capacity", prompt_length=5)
    capacity_request_before = snapshot_request(capacity_waiting)
    capacity_batch_before = snapshot_batch(batch)
    try:
        lifecycle.admit_request(
            None,
            batch,
            capacity_waiting,
            completed,
            max_batch_capacity=2,
        )
    except ValueError as exc:
        assert "capacity" in str(exc).lower()
    else:
        raise AssertionError("Capacity admission unexpectedly succeeded")
    assert_request_unchanged(capacity_waiting, capacity_request_before)
    assert_batch_unchanged(batch, capacity_batch_before)

    longer_waiting = pristine_waiting("longer", prompt_length=9)
    longer_request_before = snapshot_request(longer_waiting)
    longer_batch_before = snapshot_batch(batch)
    try:
        lifecycle.admit_request(
            None,
            batch,
            longer_waiting,
            completed,
            max_batch_capacity=3,
        )
    except lifecycle.AdmissionDeferredError as exc:
        assert "retry" in str(exc).lower()
    else:
        raise AssertionError("Longer-cache admission unexpectedly succeeded")
    assert_request_unchanged(longer_waiting, longer_request_before)
    assert_batch_unchanged(batch, longer_batch_before)
    assert completed == {}


def test_late_layer_failure_rolls_back_whole_admission() -> None:
    batch = synthetic_batch(batch_size=1, sequence_length=8)
    waiting = pristine_waiting("late-layer", prompt_length=6)
    completed: dict[str, lifecycle.RequestState] = {}
    batch_before = snapshot_batch(batch)
    request_before = snapshot_request(waiting)

    original_prefill = lifecycle._prefill_single

    def corrupt_late_layer(cache: DynamicCache) -> None:
        layer = cache.layers[-1]
        layer.keys = torch.zeros((1, 3, 6, 4))
        layer.values = torch.zeros((1, 3, 6, 4))

    lifecycle._prefill_single = fake_prefill(
        sequence_length=6,
        mutate_cache=corrupt_late_layer,
    )
    try:
        try:
            lifecycle.admit_request(
                None,
                batch,
                waiting,
                completed,
                max_batch_capacity=2,
            )
        except ValueError as exc:
            assert "kv-head mismatch" in str(exc).lower()
        else:
            raise AssertionError("Incompatible admission unexpectedly succeeded")
    finally:
        lifecycle._prefill_single = original_prefill

    assert_batch_unchanged(batch, batch_before)
    assert_request_unchanged(waiting, request_before)
    assert completed == {}


def test_final_validation_failure_rolls_back_whole_admission() -> None:
    batch = synthetic_batch(batch_size=1, sequence_length=8)
    waiting = pristine_waiting("final-validation", prompt_length=6)
    completed: dict[str, lifecycle.RequestState] = {}
    batch_before = snapshot_batch(batch)
    request_before = snapshot_request(waiting)

    original_prefill = lifecycle._prefill_single
    original_validate = lifecycle.validate_active_batch
    validation_calls = 0

    def failing_validation(candidate: lifecycle.ActiveBatch) -> None:
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls == 2:
            raise RuntimeError("injected final admission validation failure")
        original_validate(candidate)

    lifecycle._prefill_single = fake_prefill(sequence_length=6)
    lifecycle.validate_active_batch = failing_validation
    try:
        try:
            lifecycle.admit_request(
                None,
                batch,
                waiting,
                completed,
                max_batch_capacity=2,
            )
        except RuntimeError as exc:
            assert "injected final" in str(exc)
        else:
            raise AssertionError("Final validation unexpectedly succeeded")
    finally:
        lifecycle._prefill_single = original_prefill
        lifecycle.validate_active_batch = original_validate

    assert validation_calls == 2
    assert_batch_unchanged(batch, batch_before)
    assert_request_unchanged(waiting, request_before)
    assert completed == {}


def _peak_rss_bytes() -> int:
    """Return the process peak working set without adding a dependency."""

    class ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    get_memory_info = kernel32.K32GetProcessMemoryInfo
    get_memory_info.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemoryCountersEx),
        ctypes.c_ulong,
    )
    get_memory_info.restype = ctypes.c_int
    process = kernel32.GetCurrentProcess()
    ok = get_memory_info(
        process,
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def assert_parity(
    requests: list[lifecycle.RequestState],
    completed: dict[str, lifecycle.RequestState],
    references: dict[str, list[int]],
) -> None:
    for request in requests:
        actual = completed[request.request_id].generated_token_ids
        assert actual == references[request.request_id], request.request_id


def test_actual_model_successive_admissions_and_retry() -> None:
    tokenizer, model = lifecycle.load_tokenizer_and_model()
    completed: dict[str, lifecycle.RequestState] = {}
    metrics: list[dict[str, object]] = []
    merge_operations = 0

    initial = [
        lifecycle.create_request(
            tokenizer,
            request_id="A",
            prompt="?",
            max_new_tokens=2,
            eos_token_ids=(),
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="B",
            prompt="Hi.",
            max_new_tokens=8,
            eos_token_ids=(),
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="C",
            prompt="What is machine learning?",
            max_new_tokens=2,
            eos_token_ids=(),
        ),
    ]
    waiting = [
        lifecycle.create_request(
            tokenizer,
            request_id="D",
            prompt="Say hi.",
            max_new_tokens=6,
            eos_token_ids=(),
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="E",
            prompt="OK",
            max_new_tokens=5,
            eos_token_ids=(),
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="F",
            prompt="What is artificial intelligence?",
            max_new_tokens=4,
            eos_token_ids=(),
        ),
    ]
    all_requests = [*initial, *waiting]
    references = {
        request.request_id: lifecycle.generate_reference(
            model, tokenizer, request
        )
        for request in all_requests
    }
    batch = lifecycle.start_requests(model, initial, completed)

    def admit_and_record(request: lifecycle.RequestState) -> None:
        nonlocal merge_operations
        assert batch.cache is not None
        width_before = batch.cache.get_seq_length()
        batch_before = len(batch.requests)
        logical_before = {
            active.request_id: active.logical_next_position
            for active in batch.requests
        }
        gap = width_before - len(request.prompt_token_ids)
        status = lifecycle.admit_request(
            model,
            batch,
            request,
            completed,
            max_batch_capacity=4,
        )
        assert status == "admitted"
        merge_operations += 1
        metrics.append(
            {
                "request_id": request.request_id,
                "batch_before": batch_before,
                "batch_after": len(batch.requests),
                "physical_width": width_before,
                "prefix_padding": gap,
                "logical_positions_before": logical_before,
                "logical_positions_after": {
                    active.request_id: active.logical_next_position
                    for active in batch.requests
                },
            }
        )

    # Admission D, then a noncontiguous removal of initial rows A and C.
    admit_and_record(waiting[0])
    finished = lifecycle.decode_one_iteration(model, batch, completed)
    assert finished == ["A", "C"]
    assert [request.request_id for request in batch.requests] == ["B", "D"]

    # E and F enter on successive decode iterations with no removal between.
    admit_and_record(waiting[1])
    assert lifecycle.decode_one_iteration(model, batch, completed) == []
    admit_and_record(waiting[2])
    assert [request.request_id for request in batch.requests] == [
        "B",
        "D",
        "E",
        "F",
    ]
    lifecycle.run_until_empty(model, batch, completed)
    assert_parity(all_requests, completed, references)

    assert merge_operations == 3
    assert [entry["physical_width"] for entry in metrics] == [35, 36, 37]
    assert [entry["prefix_padding"] for entry in metrics] == [2, 5, 2]

    # A fresh request starts after the active cache has been cleared.
    retired_cache = batch.cache
    fresh = lifecycle.create_request(
        tokenizer,
        request_id="fresh",
        prompt="Reply with exactly: OK",
        max_new_tokens=4,
        eos_token_ids=(),
    )
    fresh_reference = lifecycle.generate_reference(model, tokenizer, fresh)
    status = lifecycle.admit_request(
        model,
        batch,
        fresh,
        completed,
        max_batch_capacity=2,
    )
    assert status == "started_fresh"
    assert batch.cache is not retired_cache

    # max=1 and first-token EOS complete in prefill without touching active state.
    immediate = lifecycle.create_request(
        tokenizer,
        request_id="immediate",
        prompt="?",
        max_new_tokens=1,
    )
    immediate_reference = lifecycle.generate_reference(
        model, tokenizer, immediate
    )
    active_before_immediate = snapshot_batch(batch)
    assert (
        lifecycle.admit_request(
            model,
            batch,
            immediate,
            completed,
            max_batch_capacity=2,
        )
        == "completed_during_prefill"
    )
    assert_batch_unchanged(batch, active_before_immediate)
    assert immediate.generated_token_ids == immediate_reference

    eos_probe = lifecycle.create_request(
        tokenizer,
        request_id="eos-probe",
        prompt="Output only the word OK.",
        max_new_tokens=1,
        eos_token_ids=(),
    )
    first_token = lifecycle.generate_reference(model, tokenizer, eos_probe)[0]
    prefill_eos = lifecycle.create_request(
        tokenizer,
        request_id="prefill-eos",
        prompt="Output only the word OK.",
        max_new_tokens=5,
        eos_token_ids=(first_token,),
    )
    prefill_eos_reference = lifecycle.generate_reference(
        model, tokenizer, prefill_eos
    )
    active_before_eos = snapshot_batch(batch)
    assert (
        lifecycle.admit_request(
            model,
            batch,
            prefill_eos,
            completed,
            max_batch_capacity=2,
        )
        == "completed_during_prefill"
    )
    assert_batch_unchanged(batch, active_before_eos)
    assert prefill_eos.generated_token_ids == prefill_eos_reference
    lifecycle.run_until_empty(model, batch, completed)
    assert fresh.generated_token_ids == fresh_reference

    # A longer waiting prompt is pristine after deferral, then succeeds once
    # six decode iterations grow the active physical cache from 31 to 37.
    short_active = lifecycle.create_request(
        tokenizer,
        request_id="retry-active",
        prompt="?",
        max_new_tokens=12,
        eos_token_ids=(),
    )
    longer_waiting = lifecycle.create_request(
        tokenizer,
        request_id="retry-waiting",
        prompt="Explain quantum computing in one sentence.",
        max_new_tokens=4,
        eos_token_ids=(),
    )
    retry_references = {
        request.request_id: lifecycle.generate_reference(
            model, tokenizer, request
        )
        for request in (short_active, longer_waiting)
    }
    retry_completed: dict[str, lifecycle.RequestState] = {}
    retry_batch = lifecycle.start_requests(
        model, [short_active], retry_completed
    )
    deferred_request_before = snapshot_request(longer_waiting)
    deferred_batch_before = snapshot_batch(retry_batch)
    try:
        lifecycle.admit_request(
            model,
            retry_batch,
            longer_waiting,
            retry_completed,
            max_batch_capacity=2,
        )
    except lifecycle.AdmissionDeferredError:
        pass
    else:
        raise AssertionError("Longer waiting request was not deferred")
    assert_request_unchanged(longer_waiting, deferred_request_before)
    assert_batch_unchanged(retry_batch, deferred_batch_before)

    for _ in range(6):
        assert lifecycle.decode_one_iteration(
            model, retry_batch, retry_completed
        ) == []
    assert retry_batch.cache is not None
    assert retry_batch.cache.get_seq_length() == len(
        longer_waiting.prompt_token_ids
    )
    assert (
        lifecycle.admit_request(
            model,
            retry_batch,
            longer_waiting,
            retry_completed,
            max_batch_capacity=2,
        )
        == "admitted"
    )
    lifecycle.run_until_empty(model, retry_batch, retry_completed)
    assert_parity(
        [short_active, longer_waiting],
        retry_completed,
        retry_references,
    )

    print("Admission metrics:")
    for entry in metrics:
        print(f"  {entry}")
    print(f"Cache merge operations: {merge_operations}")
    print(f"Peak RSS: {_peak_rss_bytes()} bytes")


def test_prefill_completion_rollback_on_nonempty_batch() -> None:
    tokenizer, model = lifecycle.load_tokenizer_and_model()
    active = [
        lifecycle.create_request(
            tokenizer,
            request_id="survivor-a",
            prompt="Hi.",
            max_new_tokens=6,
            eos_token_ids=(),
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="survivor-b",
            prompt="What is machine learning?",
            max_new_tokens=6,
            eos_token_ids=(),
        ),
    ]
    completed: dict[str, lifecycle.RequestState] = {}
    batch = lifecycle.start_requests(model, active, completed)

    incoming = lifecycle.create_request(
        tokenizer,
        request_id="prefill-complete",
        prompt="?",
        max_new_tokens=1,
        eos_token_ids=(),
    )
    incoming_object_id = id(incoming)
    incoming_snapshot = snapshot_request(incoming)
    batch_snapshot = snapshot_batch(batch)
    survivor_snapshots = snapshot_survivor_runtime(batch)
    completed_snapshot, completed_keys = snapshot_completed(completed)

    original_validate = lifecycle.validate_active_batch
    validation_calls = 0

    def failing_validate(candidate: lifecycle.ActiveBatch) -> None:
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls == 2:
            raise RuntimeError(
                "injected prefill completion rollback failure"
            )
        original_validate(candidate)

    lifecycle.validate_active_batch = failing_validate
    try:
        try:
            lifecycle.admit_request(
                model,
                batch,
                incoming,
                completed,
                max_batch_capacity=3,
            )
        except RuntimeError as exc:
            assert "injected prefill completion rollback failure" in str(exc)
        else:
            raise AssertionError("Prefill completion unexpectedly succeeded")
    finally:
        lifecycle.validate_active_batch = original_validate

    assert validation_calls == 2
    assert id(incoming) == incoming_object_id
    assert_request_unchanged(incoming, incoming_snapshot)
    assert_completed_unchanged(completed, completed_snapshot, completed_keys)
    assert_batch_unchanged(batch, batch_snapshot)
    for request in batch.requests:
        assert_request_unchanged(
            request, survivor_snapshots[request.request_id]
        )


def test_survivor_state_invariants_across_successive_admissions() -> None:
    tokenizer, model = lifecycle.load_tokenizer_and_model()
    completed: dict[str, lifecycle.RequestState] = {}
    active = [
        lifecycle.create_request(
            tokenizer,
            request_id="inv-A",
            prompt="?",
            max_new_tokens=3,
            eos_token_ids=(),
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="inv-B",
            prompt="Hi.",
            max_new_tokens=8,
            eos_token_ids=(),
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="inv-C",
            prompt="What is machine learning?",
            max_new_tokens=3,
            eos_token_ids=(),
        ),
    ]
    waiting = [
        lifecycle.create_request(
            tokenizer,
            request_id="inv-D",
            prompt="Say hi.",
            max_new_tokens=6,
            eos_token_ids=(),
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="inv-E",
            prompt="OK",
            max_new_tokens=5,
            eos_token_ids=(),
        ),
    ]
    all_requests = [*active, *waiting]
    references = {
        request.request_id: lifecycle.generate_reference(
            model, tokenizer, request
        )
        for request in all_requests
    }
    batch = lifecycle.start_requests(model, active, completed)
    assert lifecycle.decode_one_iteration(model, batch, completed) == []

    survivor_states = snapshot_survivor_runtime(batch)
    survivor_cache_rows = snapshot_cache_rows(batch)
    status = lifecycle.admit_request(
        model,
        batch,
        waiting[0],
        completed,
        max_batch_capacity=4,
    )
    assert status == "admitted"
    assert_survivors_unchanged(batch, survivor_states)
    assert_survivor_cache_rows_unchanged(batch, survivor_cache_rows)
    assert_batch_alignment(batch)
    admitted = next(request for request in batch.requests if request.request_id == "inv-D")
    assert admitted.logical_next_position == len(admitted.prompt_token_ids)
    assert admitted.pending_token == admitted.generated_token_ids[-1]

    finished = lifecycle.decode_one_iteration(model, batch, completed)
    assert finished == ["inv-A", "inv-C"]
    assert [request.request_id for request in batch.requests] == ["inv-B", "inv-D"]

    survivor_states = snapshot_survivor_runtime(batch)
    survivor_cache_rows = snapshot_cache_rows(batch)
    status = lifecycle.admit_request(
        model,
        batch,
        waiting[1],
        completed,
        max_batch_capacity=4,
    )
    assert status == "admitted"
    assert_survivors_unchanged(batch, survivor_states)
    assert_survivor_cache_rows_unchanged(batch, survivor_cache_rows)
    assert_batch_alignment(batch)
    admitted = next(request for request in batch.requests if request.request_id == "inv-E")
    assert admitted.logical_next_position == len(admitted.prompt_token_ids)
    assert admitted.pending_token == admitted.generated_token_ids[-1]

    lifecycle.run_until_empty(model, batch, completed)
    assert_parity(all_requests, completed, references)


TESTS = (
    test_capacity_and_deferral_preserve_original_request,
    test_late_layer_failure_rolls_back_whole_admission,
    test_final_validation_failure_rolls_back_whole_admission,
    test_prefill_completion_rollback_on_nonempty_batch,
    test_survivor_state_invariants_across_successive_admissions,
    test_actual_model_successive_admissions_and_retry,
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
