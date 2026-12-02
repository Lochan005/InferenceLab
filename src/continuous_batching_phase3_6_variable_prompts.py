"""
Experiment 14, Phase 3.6: variable-length initial prompt batching.

Left-pads unequal prompt lengths to a shared prefill width, uses per-row
attention masks and prefill position_ids, and keeps per-request logical
positions after prefill. Reuses the validated Phase 3.5 decode and removal
lifecycle. Successive admissions remain out of scope.
"""

from __future__ import annotations

import torch
from transformers import AutoTokenizer, DynamicCache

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
    """Build left-padded input_ids, masks, and position_ids for joint prefill."""
    if not requests:
        raise ValueError("At least one request is required for prefill batching")

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError("Tokenizer has no pad_token_id")

    unpadded_lengths = [len(request.prompt_token_ids) for request in requests]
    max_width = max(unpadded_lengths)

    padded_rows: list[list[int]] = []
    mask_rows: list[list[int]] = []
    for request, unpadded_length in zip(requests, unpadded_lengths):
        left_pad = max_width - unpadded_length
        padded_rows.append(
            [pad_token_id] * left_pad + list(request.prompt_token_ids)
        )
        mask_rows.append([0] * left_pad + [1] * unpadded_length)

    input_ids = torch.tensor(padded_rows, dtype=torch.long, device=DEVICE)
    attention_mask = torch.tensor(mask_rows, dtype=torch.long, device=DEVICE)
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids = position_ids.masked_fill(attention_mask == 0, 0)
    return input_ids, attention_mask, position_ids, unpadded_lengths


def prefill_variable_length_requests(
    model,
    requests: list[RequestState],
    tokenizer: AutoTokenizer,
) -> ActiveBatch:
    """Prefill a batch of unequal-length prompts in one left-padded forward pass."""
    if not requests:
        return ActiveBatch()

    request_ids = [request.request_id for request in requests]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("Initial request IDs must be unique")

    input_ids, attention_mask, position_ids, unpadded_lengths = (
        build_left_padded_prefill_tensors(requests, tokenizer)
    )
    cache = DynamicCache(config=model.config)

    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
    cache = outputs.past_key_values
    if not isinstance(cache, DynamicCache):
        raise TypeError(f"Expected DynamicCache, got {type(cache).__name__}")

    physical_width = int(cache.get_seq_length())
    if physical_width != input_ids.shape[1]:
        raise RuntimeError(
            "Prefill cache width does not match padded input width: "
            f"cache={physical_width}, input={input_ids.shape[1]}"
        )

    next_tokens = torch.argmax(outputs.logits[:, -1], dim=-1)
    for row, request in enumerate(requests):
        request.logical_next_position = unpadded_lengths[row]
        request.record_selected_token(int(next_tokens[row].item()))

    return ActiveBatch(
        requests=requests.copy(),
        cache=cache,
        attention_mask=attention_mask,
    )


def start_variable_requests(
    model,
    requests: list[RequestState],
    completed: dict[str, RequestState],
    tokenizer: AutoTokenizer,
) -> ActiveBatch:
    if completed:
        duplicate_ids = {request.request_id for request in requests}.intersection(
            completed
        )
        if duplicate_ids:
            raise ValueError(
                f"Initial request IDs already completed: {sorted(duplicate_ids)}"
            )
    batch = prefill_variable_length_requests(model, requests, tokenizer)
    remove_completed_requests(batch, completed)
    return batch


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