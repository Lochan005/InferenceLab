"""Phase 3.6 variable-length initial prompt batching tests.

Run directly:

    .venv\\Scripts\\python.exe tests\\test_variable_length_prompt_batching.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import continuous_batching_phase3_5_lifecycle as lifecycle  # noqa: E402
import continuous_batching_phase3_6_variable_prompts as phase36  # noqa: E402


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
        assert tuple(result.prompt_token_ids) == tuple(request.prompt_token_ids)


def test_left_padded_tensor_construction() -> None:
    """Masks come from lengths, not token identity (pad id may equal EOS id 2)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(phase36.MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    requests = [
        lifecycle.RequestState(
            request_id="r0",
            prompt="?",
            prompt_token_ids=(10, 11, 12),
            max_new_tokens=3,
            eos_token_ids=(99,),
        ),
        lifecycle.RequestState(
            request_id="r1",
            prompt="longer",
            prompt_token_ids=(2, 20, 21, 22, 23),
            max_new_tokens=3,
            eos_token_ids=(99,),
        ),
    ]

    input_ids, attention_mask, position_ids, unpadded_lengths = (
        lifecycle.build_left_padded_prefill_tensors(
            requests,
            pad_token_id=int(tokenizer.pad_token_id),
        )
    )
    assert unpadded_lengths == [3, 5]
    assert input_ids.shape == (2, 5)
    assert attention_mask.shape == (2, 5)
    assert position_ids.shape == (2, 5)

    pad_id = int(tokenizer.pad_token_id)
    assert input_ids[0, 0].item() == pad_id
    assert input_ids[0, 1].item() == pad_id
    assert attention_mask[0, 0].item() == 0
    assert attention_mask[0, 1].item() == 0
    assert attention_mask[0, 2:].tolist() == [1, 1, 1]
    assert position_ids[0, 0].item() == 0
    assert position_ids[0, 1].item() == 0
    assert position_ids[0, 2:].tolist() == [0, 1, 2]

    assert input_ids[1].tolist() == [2, 20, 21, 22, 23]
    assert attention_mask[1].tolist() == [1, 1, 1, 1, 1]
    assert position_ids[1].tolist() == [0, 1, 2, 3, 4]


def test_variable_length_prefill_shapes_and_logical_positions() -> None:
    tokenizer, model = phase36.load_tokenizer_and_model()
    requests = [
        phase36.create_request(tokenizer, request_id="A", prompt="?", max_new_tokens=4),
        phase36.create_request(
            tokenizer,
            request_id="B",
            prompt="What is machine learning?",
            max_new_tokens=4,
        ),
        phase36.create_request(
            tokenizer,
            request_id="C",
            prompt="Explain quantum computing in one sentence.",
            max_new_tokens=4,
        ),
    ]
    unpadded = [len(request.prompt_token_ids) for request in requests]
    max_width = max(unpadded)

    input_ids, attention_mask, position_ids, lengths = (
        lifecycle.build_left_padded_prefill_tensors(
            requests,
            pad_token_id=int(tokenizer.pad_token_id),
        )
    )
    assert lengths == unpadded
    assert input_ids.shape == (3, max_width)
    assert bool(torch.all(attention_mask.sum(dim=1) == torch.tensor(lengths)))

    completed: dict[str, lifecycle.RequestState] = {}
    batch = lifecycle.start_requests(model, requests, completed)
    assert batch.cache is not None
    assert batch.attention_mask is not None
    assert batch.cache.get_seq_length() == max_width
    assert batch.attention_mask.shape == (len(batch.requests), max_width)

    logical_by_id = {
        request.request_id: request.logical_next_position
        for request in batch.requests
    }
    unpadded_by_id = {
        request.request_id: len(request.prompt_token_ids)
        for request in requests
        if request.request_id in logical_by_id
    }
    assert logical_by_id == unpadded_by_id
    phase36.validate_active_batch(batch)


def test_actual_model_mixed_lengths_and_lifecycle() -> None:
    tokenizer, model = phase36.load_tokenizer_and_model()

    # max=1 short row completes during prefill; others continue decoding.
    mixed = [
        phase36.create_request(tokenizer, request_id="mixed-short", prompt="?", max_new_tokens=1),
        phase36.create_request(
            tokenizer,
            request_id="mixed-mid",
            prompt="Hi.",
            max_new_tokens=5,
        ),
        phase36.create_request(
            tokenizer,
            request_id="mixed-long",
            prompt="What is machine learning?",
            max_new_tokens=10,
        ),
    ]
    mixed_refs = {
        request.request_id: phase36.generate_reference(model, tokenizer, request)
        for request in mixed
    }
    mixed_completed: dict[str, lifecycle.RequestState] = {}
    mixed_batch = lifecycle.start_requests(model, mixed, mixed_completed)
    assert "mixed-short" in mixed_completed
    assert mixed_completed["mixed-short"].completion_reason == "max_new_tokens"
    assert [request.request_id for request in mixed_batch.requests] == [
        "mixed-mid",
        "mixed-long",
    ]
    assert lifecycle._cache_batch_size(mixed_batch.cache) == 2
    assert mixed_batch.attention_mask.shape[0] == 2
    phase36.run_until_empty(model, mixed_batch, mixed_completed)
    assert_completed_matches_references(mixed, mixed_completed, mixed_refs)

    # Natural EOS on two unequal-length outer rows; middle survives.
    eos_requests = [
        phase36.create_request(
            tokenizer,
            request_id="eos-left",
            prompt="Reply with exactly: OK",
            max_new_tokens=10,
        ),
        phase36.create_request(
            tokenizer,
            request_id="eos-mid",
            prompt="?",
            max_new_tokens=8,
        ),
        phase36.create_request(
            tokenizer,
            request_id="eos-right",
            prompt="Output only the word OK.",
            max_new_tokens=10,
        ),
    ]
    eos_refs = {
        request.request_id: phase36.generate_reference(model, tokenizer, request)
        for request in eos_requests
    }
    eos_completed: dict[str, lifecycle.RequestState] = {}
    eos_batch = lifecycle.start_requests(model, eos_requests, eos_completed)

    pre_decode_cache_len = eos_batch.cache.get_seq_length()
    survivor_key_prefix = [
        layer.keys[1, :, :pre_decode_cache_len, :].clone()
        for layer in eos_batch.cache.layers
    ]
    survivor_mask = eos_batch.attention_mask[1].clone()
    finished = phase36.decode_one_iteration(
        model, eos_batch, eos_completed
    )
    assert finished == ["eos-left", "eos-right"]
    assert [request.request_id for request in eos_batch.requests] == ["eos-mid"]
    assert eos_batch.attention_mask.shape[0] == 1
    post_decode_cache_len = eos_batch.cache.get_seq_length()
    assert post_decode_cache_len == pre_decode_cache_len + 1
    for layer_index, layer in enumerate(eos_batch.cache.layers):
        assert torch.equal(
            layer.keys[0, :, :pre_decode_cache_len, :],
            survivor_key_prefix[layer_index],
        )
    expected_mask = torch.cat(
        [
            survivor_mask,
            survivor_mask.new_ones((1,), dtype=survivor_mask.dtype),
        ]
    )
    assert torch.equal(eos_batch.attention_mask[0], expected_mask)

    phase36.run_until_empty(model, eos_batch, eos_completed)
    assert_completed_matches_references(eos_requests, eos_completed, eos_refs)
    assert eos_completed["eos-left"].generated_token_ids[-1] == 2
    assert eos_completed["eos-right"].generated_token_ids[-1] == 2


TESTS = (
    test_left_padded_tensor_construction,
    test_variable_length_prefill_shapes_and_logical_positions,
    test_actual_model_mixed_lengths_and_lifecycle,
)


def main() -> None:
    failures: list[tuple[str, BaseException]] = []
    for test in TESTS:
        try:
            test()
            print(f"PASS {test.__name__}")
        except BaseException as exc:
            failures.append((test.__name__, exc))
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
            traceback.print_exc()

    if failures:
        print(f"\n{len(failures)}/{len(TESTS)} tests failed")
        raise SystemExit(1)
    print(f"\n{len(TESTS)}/{len(TESTS)} tests passed")


if __name__ == "__main__":
    main()