"""Phase 3.5 independent request lifecycle tests.

Run directly:

    .venv\\Scripts\\python.exe tests\\test_independent_request_lifecycle.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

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
) -> DynamicCache:
    data = []
    for layer_index in range(layers):
        keys = torch.zeros((batch_size, 2, sequence_length, 4))
        values = torch.zeros_like(keys)
        for row in range(batch_size):
            keys[row].fill_(100 * layer_index + row)
            values[row].fill_(1000 + 100 * layer_index + row)
        data.append((keys, values))
    return DynamicCache(ddp_cache_data=data)


def synthetic_request(
    request_id: str,
    *,
    max_new_tokens: int,
    eos_token_ids: tuple[int, ...] = (2,),
    logical_position: int = 10,
) -> lifecycle.RequestState:
    request = lifecycle.RequestState(
        request_id=request_id,
        prompt=f"prompt-{request_id}",
        prompt_token_ids=(1, 2, 3),
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
    )
    request.logical_next_position = logical_position
    return request


def assert_completed_matches_references(
    requests: list[lifecycle.RequestState],
    completed: dict[str, lifecycle.RequestState],
    references: dict[str, list[int]],
) -> None:
    for request in requests:
        assert request.request_id in completed
        result = completed[request.request_id]
        assert result.generated_token_ids == references[request.request_id]
        assert result.pending_token == result.generated_token_ids[-1]
        assert result.generated_count <= result.max_new_tokens
        assert tuple(result.prompt_token_ids) == tuple(request.prompt_token_ids)


def test_completion_reason_determinism() -> None:
    eos_only = synthetic_request("eos", max_new_tokens=5)
    eos_only.record_selected_token(2)
    assert eos_only.completion_reason == "eos"

    max_only = synthetic_request("max", max_new_tokens=1)
    max_only.record_selected_token(99)
    assert max_only.completion_reason == "max_new_tokens"

    both = synthetic_request("both", max_new_tokens=1)
    both.record_selected_token(2)
    assert both.completion_reason == "eos_and_max_new_tokens"


def test_noncontiguous_simultaneous_removal_keeps_state_aligned() -> None:
    requests = [
        synthetic_request("A", max_new_tokens=1),
        synthetic_request("B", max_new_tokens=5),
        synthetic_request("C", max_new_tokens=1),
    ]
    for request, token in zip(requests, (10, 11, 12)):
        request.record_selected_token(token)

    cache = make_cache(batch_size=3, sequence_length=10)
    expected_keys = [
        layer.keys[1].clone() for layer in cache.layers
    ]
    expected_values = [
        layer.values[1].clone() for layer in cache.layers
    ]
    mask = torch.stack(
        [
            torch.full((10,), 1, dtype=torch.long),
            torch.full((10,), 2, dtype=torch.long),
            torch.full((10,), 3, dtype=torch.long),
        ]
    )
    batch = lifecycle.ActiveBatch(
        requests=requests,
        cache=cache,
        attention_mask=mask,
    )
    completed: dict[str, lifecycle.RequestState] = {}

    finished = lifecycle.remove_completed_requests(batch, completed)
    assert finished == ["A", "C"]
    assert [request.request_id for request in batch.requests] == ["B"]
    assert batch.requests[0].pending_token == 11
    assert batch.requests[0].logical_next_position == 10
    assert torch.equal(
        batch.attention_mask,
        torch.full((1, 10), 2, dtype=torch.long),
    )
    for layer_index, layer in enumerate(batch.cache.layers):
        assert torch.equal(layer.keys[0], expected_keys[layer_index])
        assert torch.equal(layer.values[0], expected_values[layer_index])
    lifecycle.validate_active_batch(batch)


def test_all_finished_clears_cache_and_mask() -> None:
    requests = [
        synthetic_request("A", max_new_tokens=1),
        synthetic_request("B", max_new_tokens=1),
    ]
    for request, token in zip(requests, (10, 11)):
        request.record_selected_token(token)
    old_cache = make_cache(batch_size=2, sequence_length=10)
    batch = lifecycle.ActiveBatch(
        requests=requests,
        cache=old_cache,
        attention_mask=torch.ones((2, 10), dtype=torch.long),
    )
    completed: dict[str, lifecycle.RequestState] = {}

    lifecycle.remove_completed_requests(batch, completed)
    assert batch.is_empty
    assert batch.cache is None
    assert batch.attention_mask is None
    assert old_cache is not None
    lifecycle.validate_active_batch(batch)


def test_actual_model_lifecycle_scenarios() -> None:
    tokenizer, model = lifecycle.load_tokenizer_and_model()

    # Scenario 1: independent limits {1, 5, 16}. Request A completes in
    # prefill while B and C remain in the cache and continue.
    mixed = [
        lifecycle.create_request(
            tokenizer,
            request_id="mixed-A",
            prompt="What is machine learning?",
            max_new_tokens=1,
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="mixed-B",
            prompt="What is artificial intelligence?",
            max_new_tokens=5,
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="mixed-C",
            prompt="What is deep learning?",
            max_new_tokens=16,
        ),
    ]
    mixed_references = {
        request.request_id: lifecycle.generate_reference(
            model, tokenizer, request
        )
        for request in mixed
    }
    mixed_completed: dict[str, lifecycle.RequestState] = {}
    mixed_batch = lifecycle.start_requests(
        model, mixed, mixed_completed
    )
    assert "mixed-A" in mixed_completed
    assert [request.request_id for request in mixed_batch.requests] == [
        "mixed-B",
        "mixed-C",
    ]
    assert lifecycle._cache_batch_size(mixed_batch.cache) == 2
    lifecycle.run_until_empty(model, mixed_batch, mixed_completed)
    assert_completed_matches_references(
        mixed, mixed_completed, mixed_references
    )
    assert mixed_completed["mixed-A"].completion_reason == "max_new_tokens"
    assert mixed_completed["mixed-B"].completion_reason == "max_new_tokens"

    # Scenario 2: rows 0 and 2 emit the model's configured EOS token (2) on
    # the same iteration; the middle row survives.
    eos_batch_requests = [
        lifecycle.create_request(
            tokenizer,
            request_id="eos-left",
            prompt="Reply with exactly: OK",
            max_new_tokens=10,
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="eos-middle",
            prompt="Why is the sky blue?",
            max_new_tokens=6,
        ),
        lifecycle.create_request(
            tokenizer,
            request_id="eos-right",
            prompt="Output only the word OK.",
            max_new_tokens=10,
        ),
    ]
    eos_references = {
        request.request_id: lifecycle.generate_reference(
            model, tokenizer, request
        )
        for request in eos_batch_requests
    }
    eos_completed: dict[str, lifecycle.RequestState] = {}
    eos_batch = lifecycle.start_requests(
        model, eos_batch_requests, eos_completed
    )
    assert not eos_completed
    finished = lifecycle.decode_one_iteration(
        model, eos_batch, eos_completed
    )
    assert finished == ["eos-left", "eos-right"]
    assert [request.request_id for request in eos_batch.requests] == [
        "eos-middle"
    ]
    lifecycle.run_until_empty(model, eos_batch, eos_completed)
    assert_completed_matches_references(
        eos_batch_requests, eos_completed, eos_references
    )
    assert eos_completed["eos-left"].completion_reason == "eos"
    assert eos_completed["eos-right"].completion_reason == "eos"
    assert eos_completed["eos-left"].generated_token_ids[-1] == 2
    assert eos_completed["eos-right"].generated_token_ids[-1] == 2

    # Scenario 3: deterministic first-token EOS override. Transformers treats
    # the request-specific ID exactly like any configured EOS ID.
    probe = lifecycle.create_request(
        tokenizer,
        request_id="first-token-probe",
        prompt="Reply with exactly: OK",
        max_new_tokens=1,
        eos_token_ids=(),
    )
    first_token = lifecycle.generate_reference(
        model, tokenizer, probe
    )[0]
    first_eos = lifecycle.create_request(
        tokenizer,
        request_id="first-eos",
        prompt="Reply with exactly: OK",
        max_new_tokens=5,
        eos_token_ids=(first_token,),
    )
    eos_and_max = lifecycle.create_request(
        tokenizer,
        request_id="eos-and-max",
        prompt="Reply with exactly: OK",
        max_new_tokens=1,
        eos_token_ids=(first_token,),
    )
    first_eos_requests = [first_eos, eos_and_max]
    first_eos_references = {
        request.request_id: lifecycle.generate_reference(
            model, tokenizer, request
        )
        for request in first_eos_requests
    }
    first_eos_completed: dict[str, lifecycle.RequestState] = {}
    first_eos_batch = lifecycle.start_requests(
        model, first_eos_requests, first_eos_completed
    )
    assert first_eos_batch.is_empty
    assert first_eos_batch.cache is None
    assert first_eos_batch.attention_mask is None
    assert_completed_matches_references(
        first_eos_requests,
        first_eos_completed,
        first_eos_references,
    )
    assert first_eos_completed["first-eos"].completion_reason == "eos"
    assert (
        first_eos_completed["eos-and-max"].completion_reason
        == "eos_and_max_new_tokens"
    )

    # Scenario 4: a max=1 waiting request completes during prefill. Existing
    # active cache tensors, mask and request order must remain untouched.
    active_request = lifecycle.create_request(
        tokenizer,
        request_id="active-during-admit",
        prompt="What is machine learning?",
        max_new_tokens=4,
    )
    active_reference = lifecycle.generate_reference(
        model, tokenizer, active_request
    )
    admission_completed: dict[str, lifecycle.RequestState] = {}
    admission_batch = lifecycle.start_requests(
        model, [active_request], admission_completed
    )
    active_cache_reference = admission_batch.cache
    active_key_references = [
        layer.keys for layer in admission_batch.cache.layers
    ]
    active_key_copies = [
        layer.keys.clone() for layer in admission_batch.cache.layers
    ]
    active_mask_reference = admission_batch.attention_mask
    active_mask_copy = admission_batch.attention_mask.clone()

    immediate = lifecycle.create_request(
        tokenizer,
        request_id="immediate-max-one",
        prompt="What is deep learning?",
        max_new_tokens=1,
    )
    immediate_reference = lifecycle.generate_reference(
        model, tokenizer, immediate
    )
    status = lifecycle.admit_request(
        model,
        admission_batch,
        immediate,
        admission_completed,
        max_batch_capacity=2,
    )
    assert status == "completed_during_prefill"
    assert admission_batch.cache is active_cache_reference
    assert admission_batch.attention_mask is active_mask_reference
    assert torch.equal(admission_batch.attention_mask, active_mask_copy)
    for layer_index, layer in enumerate(admission_batch.cache.layers):
        assert layer.keys is active_key_references[layer_index]
        assert torch.equal(layer.keys, active_key_copies[layer_index])
    assert immediate.generated_token_ids == immediate_reference
    assert immediate.pending_token == immediate.generated_token_ids[-1]
    lifecycle.run_until_empty(
        model, admission_batch, admission_completed
    )
    assert active_request.generated_token_ids == active_reference

    # Scenario 5: all active requests finish, then a fresh request starts from
    # a newly prefilled cache rather than any retired cache.
    old_requests = [
        synthetic_request("retired-A", max_new_tokens=1),
        synthetic_request("retired-B", max_new_tokens=1),
    ]
    for request, token in zip(old_requests, (20, 21)):
        request.record_selected_token(token)
    retired_cache = make_cache(batch_size=2, sequence_length=10)
    empty_batch = lifecycle.ActiveBatch(
        requests=old_requests,
        cache=retired_cache,
        attention_mask=torch.ones((2, 10), dtype=torch.long),
    )
    empty_completed: dict[str, lifecycle.RequestState] = {}
    lifecycle.remove_completed_requests(
        empty_batch, empty_completed
    )
    assert empty_batch.cache is None

    fresh = lifecycle.create_request(
        tokenizer,
        request_id="fresh-after-empty",
        prompt="What is computer vision?",
        max_new_tokens=3,
    )
    fresh_reference = lifecycle.generate_reference(
        model, tokenizer, fresh
    )
    status = lifecycle.admit_request(
        model,
        empty_batch,
        fresh,
        empty_completed,
        max_batch_capacity=2,
    )
    assert status == "started_fresh"
    assert empty_batch.cache is not None
    assert empty_batch.cache is not retired_cache
    lifecycle.run_until_empty(model, empty_batch, empty_completed)
    assert fresh.generated_token_ids == fresh_reference
    assert empty_batch.cache is None
    assert empty_batch.attention_mask is None


TESTS = (
    test_completion_reason_determinism,
    test_noncontiguous_simultaneous_removal_keeps_state_aligned,
    test_all_finished_clears_cache_and_mask,
    test_actual_model_lifecycle_scenarios,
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
