"""
Experiment 14, Phase 3.6: variable-length initial prompt batching.

Left-pads unequal prompt lengths to a shared prefill width, uses per-row
attention masks and prefill position_ids, and keeps per-request logical
positions after prefill. Reuses the validated Phase 3.5 decode and removal
lifecycle. Successive admissions remain out of scope.
"""

from __future__ import annotations

import torch
from transformers import AutoTokenizer

import continuous_batching_phase3_5_lifecycle as lifecycle

NUM_THREADS = lifecycle.NUM_THREADS
torch.set_num_threads(NUM_THREADS)

MODEL_ID = lifecycle.MODEL_ID
DEVICE = lifecycle.DEVICE

RequestState = lifecycle.RequestState
ActiveBatch = lifecycle.ActiveBatch
create_request = lifecycle.create_request
load_tokenizer_and_model = lifecycle.load_tokenizer_and_model
decode_one_iteration = lifecycle.decode_one_iteration
run_until_empty = lifecycle.run_until_empty
remove_completed_requests = lifecycle.remove_completed_requests
generate_reference = lifecycle.generate_reference
validate_active_batch = lifecycle.validate_active_batch


def build_left_padded_prefill_tensors(
    requests: list[RequestState],
    tokenizer: AutoTokenizer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Compatibility wrapper for the unified lifecycle tensor builder."""
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError("Tokenizer has no pad_token_id")
    return lifecycle.build_left_padded_prefill_tensors(
        requests,
        pad_token_id=int(pad_token_id),
    )


def prefill_variable_length_requests(
    model,
    requests: list[RequestState],
    tokenizer: AutoTokenizer,
) -> ActiveBatch:
    """Compatibility wrapper for the unified Phase 3.5 prefill path."""
    tokenizer_pad = tokenizer.pad_token_id
    model_pad = getattr(model.config, "pad_token_id", None)
    if tokenizer_pad is None or model_pad is None:
        raise ValueError("Tokenizer and model must define pad_token_id")
    if int(tokenizer_pad) != int(model_pad):
        raise ValueError(
            "Tokenizer and model pad_token_id values differ: "
            f"tokenizer={tokenizer_pad}, model={model_pad}"
        )
    return lifecycle._prefill_requests(model, requests)


def start_variable_requests(
    model,
    requests: list[RequestState],
    completed: dict[str, RequestState],
    tokenizer: AutoTokenizer,
) -> ActiveBatch:
    """Compatibility wrapper for the unified Phase 3.5 lifecycle entry point."""
    tokenizer_pad = tokenizer.pad_token_id
    model_pad = getattr(model.config, "pad_token_id", None)
    if tokenizer_pad is None or model_pad is None:
        raise ValueError("Tokenizer and model must define pad_token_id")
    if int(tokenizer_pad) != int(model_pad):
        raise ValueError(
            "Tokenizer and model pad_token_id values differ: "
            f"tokenizer={tokenizer_pad}, model={model_pad}"
        )
    return lifecycle.start_requests(model, requests, completed)


def main() -> None:
    print(
        f"Model: {MODEL_ID} | CPU FP32 | NUM_THREADS={NUM_THREADS} | "
        "variable-length initial batching"
    )
    tokenizer, model = load_tokenizer_and_model()
    requests = [
        create_request(
            tokenizer,
            request_id="short",
            prompt="?",
            max_new_tokens=1,
        ),
        create_request(
            tokenizer,
            request_id="medium",
            prompt="What is machine learning?",
            max_new_tokens=5,
        ),
        create_request(
            tokenizer,
            request_id="long",
            prompt="Explain quantum computing in one sentence.",
            max_new_tokens=8,
        ),
    ]
    prompt_lengths = [len(request.prompt_token_ids) for request in requests]
    max_width = max(prompt_lengths)
    print(f"Unpadded prompt lengths: {prompt_lengths}")
    print(f"Padded prefill width: {max_width}")

    references = {
        request.request_id: generate_reference(model, tokenizer, request)
        for request in requests
    }
    completed: dict[str, RequestState] = {}
    batch = start_variable_requests(model, requests, completed, tokenizer)

    if batch.cache is not None:
        print(f"Post-prefill KV shape (layer 0 keys): {batch.cache.layers[0].keys.shape}")

    run_until_empty(model, batch, completed)

    print("\n--- Phase 3.6 variable-length prefill results ---")
    all_match = True
    for request in requests:
        result = completed[request.request_id]
        matches = result.generated_token_ids == references[request.request_id]
        all_match = all_match and matches
        print(
            f"{request.request_id}: unpadded_len={len(request.prompt_token_ids)} | "
            f"generated={result.generated_count} | reason={result.completion_reason} | "
            f"parity={matches}"
        )
        if not matches:
            print(f"  custom={result.generated_token_ids}")
            print(f"  ref   ={references[request.request_id]}")
    if not all_match:
        raise AssertionError("Phase 3.6 parity failed")
    print("PHASE 3.6 PARITY PASSED")


if __name__ == "__main__":
    main()