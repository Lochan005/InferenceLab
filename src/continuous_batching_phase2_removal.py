"""
Experiment 14, Phase 2: remove requests from a live DynamicCache batch.

Four equal-length requests are prefilled and decoded together. After five
generated tokens, rows 1 and 3 are removed in-place; rows 0 and 2 continue
from their retained KV state to 16 tokens. No admission or cache merging.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    GenerationConfig,
)

NUM_THREADS = 1
torch.set_num_threads(NUM_THREADS)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cpu"
DTYPE = torch.float32
BATCH_SIZE = 4
NEW_TOKENS = 16
REMOVE_AFTER_TOKENS = 5
KEEP_INDICES = (0, 2)

PROMPTS = (
    "What is machine learning?",
    "What is artificial intelligence?",
    "What is deep learning?",
    "What is computer vision?",
)


@dataclass
class RemovalResult:
    survivor_request_ids: list[int]
    survivor_prompts: list[str]
    generated_token_ids: torch.Tensor
    elapsed_s: float
    forward_passes: int
    prefill_forward_passes: int
    initial_cache_batch_size: int
    initial_cache_seq_length: int
    pre_removal_cache_batch_size: int
    post_removal_cache_batch_size: int
    pre_removal_cache_seq_length: int
    post_removal_cache_seq_length: int
    cache_state_retained: bool


def load_tokenizer_and_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


def tokenize_equal_length_prompts(tokenizer) -> dict[str, torch.Tensor]:
    token_lists = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        for prompt in PROMPTS
    ]
    lengths = [len(ids) for ids in token_lists]
    assert len(set(lengths)) == 1, (
        f"Phase 2 requires equal-length prompts, got {lengths}"
    )

    batch = tokenizer.pad(
        {"input_ids": token_lists},
        padding=True,
        return_tensors="pt",
    )
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[0] == BATCH_SIZE
    assert bool(torch.all(batch["attention_mask"] == 1)), (
        "Equal prompt lengths should require no padding in Phase 2"
    )
    return {name: tensor.to(DEVICE) for name, tensor in batch.items()}


def fixed_generation_config(tokenizer) -> GenerationConfig:
    return GenerationConfig(
        max_new_tokens=NEW_TOKENS,
        min_new_tokens=NEW_TOKENS,
        do_sample=False,
        eos_token_id=[],
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )


def cache_batch_size(cache: DynamicCache) -> int:
    """Read the actual KV tensor batch dimension from an initialized layer."""
    for layer in cache.layers:
        if layer.is_initialized and layer.keys is not None:
            return int(layer.keys.shape[0])
    raise AssertionError("DynamicCache has no initialized KV layer")


def snapshot_selected_cache_rows(
    cache: DynamicCache,
    keep_indices: torch.Tensor,
) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    """Copy survivor KV rows so in-place selection can be verified exactly."""
    snapshot: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    for layer in cache.layers:
        if (
            layer.is_initialized
            and layer.keys is not None
            and layer.values is not None
        ):
            snapshot.append(
                (
                    layer.keys.index_select(0, keep_indices).clone(),
                    layer.values.index_select(0, keep_indices).clone(),
                )
            )
        else:
            snapshot.append(None)
    return snapshot


def selected_cache_rows_are_unchanged(
    cache: DynamicCache,
    snapshot: list[tuple[torch.Tensor, torch.Tensor] | None],
) -> bool:
    if len(cache.layers) != len(snapshot):
        return False
    for layer, expected in zip(cache.layers, snapshot):
        if expected is None:
            if layer.is_initialized:
                return False
            continue
        expected_keys, expected_values = expected
        if layer.keys is None or layer.values is None:
            return False
        if not torch.equal(layer.keys, expected_keys):
            return False
        if not torch.equal(layer.values, expected_values):
            return False
    return True


def run_reference_generate(
    model,
    inputs: dict[str, torch.Tensor],
    generation_config: GenerationConfig,
) -> tuple[torch.Tensor, float]:
    prompt_width = inputs["input_ids"].shape[1]
    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            generation_config=generation_config,
        )
    elapsed_s = time.perf_counter() - start
    generated = output_ids[:, prompt_width:]
    assert generated.shape == (BATCH_SIZE, NEW_TOKENS)
    return generated, elapsed_s


def run_removal_decode(
    model,
    inputs: dict[str, torch.Tensor],
) -> RemovalResult:
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"].clone()
    prompt_width = input_ids.shape[1]
    position_ids = torch.arange(
        prompt_width, dtype=torch.long, device=input_ids.device
    ).unsqueeze(0).expand(BATCH_SIZE, -1)

    cache = DynamicCache(config=model.config)
    active_request_ids = list(range(BATCH_SIZE))
    active_prompts = list(PROMPTS)
    generated = torch.empty(
        (BATCH_SIZE, 0), dtype=torch.long, device=input_ids.device
    )
    forward_passes = 0
    prefill_forward_passes = 0

    start = time.perf_counter()
    with torch.inference_mode():
        # One and only prefill. Its final logits select generated token 1.
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        forward_passes += 1
        prefill_forward_passes += 1
        cache = outputs.past_key_values
        assert isinstance(cache, DynamicCache), type(cache)

        initial_cache_batch = cache_batch_size(cache)
        initial_cache_seq = cache.get_seq_length()
        assert initial_cache_batch == BATCH_SIZE
        assert initial_cache_seq == prompt_width

        next_tokens = torch.argmax(outputs.logits[:, -1, :], dim=-1)
        generated = torch.cat([generated, next_tokens[:, None]], dim=1)

        # Produce tokens 2..5 for all four requests.
        while generated.shape[1] < REMOVE_AFTER_TOKENS:
            past_length = cache.get_seq_length()
            attention_mask = torch.cat(
                [
                    attention_mask,
                    attention_mask.new_ones((len(active_request_ids), 1)),
                ],
                dim=1,
            )
            step_position_ids = torch.full(
                (len(active_request_ids), 1),
                past_length,
                dtype=torch.long,
                device=input_ids.device,
            )
            outputs = model(
                input_ids=next_tokens[:, None],
                attention_mask=attention_mask,
                position_ids=step_position_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            forward_passes += 1
            cache = outputs.past_key_values
            next_tokens = torch.argmax(outputs.logits[:, -1, :], dim=-1)
            generated = torch.cat([generated, next_tokens[:, None]], dim=1)

        # Remove original rows 1 and 3. The current next_tokens (token 5) have
        # not yet entered the cache, so they and every aligned state are sliced.
        keep = torch.tensor(KEEP_INDICES, dtype=torch.long, device=DEVICE)
        pre_removal_batch = cache_batch_size(cache)
        pre_removal_seq = cache.get_seq_length()
        survivor_cache_snapshot = snapshot_selected_cache_rows(cache, keep)

        cache.batch_select_indices(keep)
        active_request_ids = [active_request_ids[i] for i in KEEP_INDICES]
        active_prompts = [active_prompts[i] for i in KEEP_INDICES]
        attention_mask = attention_mask.index_select(0, keep)
        next_tokens = next_tokens.index_select(0, keep)
        generated = generated.index_select(0, keep)

        post_removal_batch = cache_batch_size(cache)
        post_removal_seq = cache.get_seq_length()
        cache_state_retained = selected_cache_rows_are_unchanged(
            cache, survivor_cache_snapshot
        )

        assert pre_removal_batch == BATCH_SIZE
        assert post_removal_batch == len(KEEP_INDICES)
        assert post_removal_seq == pre_removal_seq
        assert cache_state_retained
        assert active_request_ids == list(KEEP_INDICES)
        assert generated.shape == (
            len(KEEP_INDICES),
            REMOVE_AFTER_TOKENS,
        )
        assert attention_mask.shape[0] == len(KEEP_INDICES)
        assert next_tokens.shape[0] == len(KEEP_INDICES)
        assert prefill_forward_passes == 1

        # Continue the two survivors from token 6 through token 16.
        while generated.shape[1] < NEW_TOKENS:
            active_batch = len(active_request_ids)
            past_length = cache.get_seq_length()
            attention_mask = torch.cat(
                [
                    attention_mask,
                    attention_mask.new_ones((active_batch, 1)),
                ],
                dim=1,
            )
            step_position_ids = torch.full(
                (active_batch, 1),
                past_length,
                dtype=torch.long,
                device=input_ids.device,
            )
            outputs = model(
                input_ids=next_tokens[:, None],
                attention_mask=attention_mask,
                position_ids=step_position_ids,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            forward_passes += 1
            cache = outputs.past_key_values
            next_tokens = torch.argmax(outputs.logits[:, -1, :], dim=-1)
            generated = torch.cat([generated, next_tokens[:, None]], dim=1)

    elapsed_s = time.perf_counter() - start
    assert generated.shape == (len(KEEP_INDICES), NEW_TOKENS)
    assert forward_passes == NEW_TOKENS
    assert prefill_forward_passes == 1

    return RemovalResult(
        survivor_request_ids=active_request_ids,
        survivor_prompts=active_prompts,
        generated_token_ids=generated,
        elapsed_s=elapsed_s,
        forward_passes=forward_passes,
        prefill_forward_passes=prefill_forward_passes,
        initial_cache_batch_size=initial_cache_batch,
        initial_cache_seq_length=initial_cache_seq,
        pre_removal_cache_batch_size=pre_removal_batch,
        post_removal_cache_batch_size=post_removal_batch,
        pre_removal_cache_seq_length=pre_removal_seq,
        post_removal_cache_seq_length=post_removal_seq,
        cache_state_retained=cache_state_retained,
    )


def print_and_validate(
    reference_ids: torch.Tensor,
    reference_time_s: float,
    result: RemovalResult,
) -> None:
    print("\n--- Phase 2 dynamic removal results ---")
    print(f"Reference generation time: {reference_time_s:.3f} s")
    print(f"Custom removal time:       {result.elapsed_s:.3f} s")
    print(
        "Initial cache: "
        f"batch={result.initial_cache_batch_size}, "
        f"sequence_length={result.initial_cache_seq_length}"
    )
    print(
        "Immediately before removal: "
        f"batch={result.pre_removal_cache_batch_size}, "
        f"sequence_length={result.pre_removal_cache_seq_length}"
    )
    print(
        "Immediately after removal:  "
        f"batch={result.post_removal_cache_batch_size}, "
        f"sequence_length={result.post_removal_cache_seq_length}"
    )
    print(f"Tokens generated before removal: {REMOVE_AFTER_TOKENS}")
    print(
        "Tokens generated after removal (per survivor): "
        f"{NEW_TOKENS - REMOVE_AFTER_TOKENS}"
    )
    print(f"Custom forward passes: {result.forward_passes}")
    print(f"Prefill forward passes: {result.prefill_forward_passes}")
    print(
        "Survivors retained original cache state: "
        f"{result.cache_state_retained}"
    )

    mismatch_counts: list[int] = []
    for survivor_row, original_row in enumerate(result.survivor_request_ids):
        equal_by_token = (
            result.generated_token_ids[survivor_row]
            == reference_ids[original_row]
        )
        mismatches = int((~equal_by_token).sum().item())
        mismatch_counts.append(mismatches)
        print(
            f"Survivor original index {original_row} "
            f"({result.survivor_prompts[survivor_row]!r}): "
            f"token-by-token equal={bool(equal_by_token.all())}, "
            f"mismatches={mismatches}"
        )

    maximum_mismatches = max(mismatch_counts)
    print(f"Maximum token mismatch count: {maximum_mismatches}")
    assert maximum_mismatches == 0, (
        "Parity failed; survivor token IDs differ from reference"
    )
    assert result.prefill_forward_passes == 1, (
        "Surviving requests were unexpectedly re-prefilled"
    )
    assert result.post_removal_cache_batch_size == 2
    assert (
        result.post_removal_cache_seq_length
        == result.pre_removal_cache_seq_length
    )
    assert result.cache_state_retained
    print("PHASE 2 PARITY PASSED")


def main() -> None:
    print(
        f"Model: {MODEL_ID} | CPU FP32 | NUM_THREADS={NUM_THREADS} | "
        f"initial batch={BATCH_SIZE}"
    )
    tokenizer, model = load_tokenizer_and_model()
    inputs = tokenize_equal_length_prompts(tokenizer)
    print(f"Input tensor shape: {tuple(inputs['input_ids'].shape)}")

    reference_ids, reference_time_s = run_reference_generate(
        model,
        inputs,
        fixed_generation_config(tokenizer),
    )
    result = run_removal_decode(model, inputs)
    print_and_validate(reference_ids, reference_time_s, result)


if __name__ == "__main__":
    main()
