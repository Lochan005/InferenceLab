"""
Experiment 14, Phase 3: dynamically admit a request into a live decode batch.

Three requests start together. After five generated tokens, one is removed,
a waiting request is independently prefilled once, its KV cache is left-padded
to the active physical cache length, and its KV rows are merged into the live
DynamicCache. Logical position_ids remain per-request.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    GenerationConfig,
)
from transformers.cache_utils import DynamicLayer

NUM_THREADS = 1
torch.set_num_threads(NUM_THREADS)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cpu"
DTYPE = torch.float32
INITIAL_BATCH_SIZE = 3
CAPACITY = 3
NEW_TOKENS = 16
REMOVE_AFTER_TOKENS = 5
REMOVED_ACTIVE_ROW = 1

PROMPTS = (
    "What is machine learning?",
    "What is artificial intelligence?",
    "What is deep learning?",
    "What is computer vision?",
)
INITIAL_REQUEST_IDS = (0, 1, 2)
WAITING_REQUEST_ID = 3
EXPECTED_COMPLETED_IDS = (0, 2, 3)


@dataclass
class AdmissionResult:
    completed_token_ids: dict[int, list[int]]
    removed_request_tokens: int
    elapsed_s: float
    total_forward_passes: int
    decode_forward_passes: int
    post_admission_forward_passes: int
    initial_prefill_passes: int
    waiting_prefill_passes: int
    initial_cache_shape: tuple[int, ...]
    pre_removal_cache_shape: tuple[int, ...]
    post_removal_cache_shape: tuple[int, ...]
    waiting_cache_shape: tuple[int, ...]
    aligned_waiting_cache_shape: tuple[int, ...]
    merged_cache_shape: tuple[int, ...]
    final_cache_shape: tuple[int, ...]
    survivor_cache_retained_after_removal: bool
    survivor_cache_retained_after_admission: bool
    waiting_cache_retained_after_admission: bool


def load_tokenizer_and_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


def tokenize_prompts(tokenizer) -> tuple[list[list[int]], dict[str, torch.Tensor]]:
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
        f"Phase 3 uses equal-length prompts, got {lengths}"
    )

    all_inputs = tokenizer.pad(
        {"input_ids": token_lists},
        padding=True,
        return_tensors="pt",
    )
    assert bool(torch.all(all_inputs["attention_mask"] == 1))
    return token_lists, {
        name: tensor.to(DEVICE) for name, tensor in all_inputs.items()
    }


def prepare_rows(
    tokenizer,
    token_lists: list[list[int]],
    row_ids: tuple[int, ...],
) -> dict[str, torch.Tensor]:
    batch = tokenizer.pad(
        {"input_ids": [token_lists[i] for i in row_ids]},
        padding=True,
        return_tensors="pt",
    )
    assert bool(torch.all(batch["attention_mask"] == 1))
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


def first_kv_shape(cache: DynamicCache) -> tuple[int, ...]:
    for layer in cache.layers:
        if layer.is_initialized and layer.keys is not None:
            return tuple(layer.keys.shape)
    raise AssertionError("DynamicCache has no initialized KV layer")


def cache_batch_size(cache: DynamicCache) -> int:
    return first_kv_shape(cache)[0]


def snapshot_cache(
    cache: DynamicCache,
    indices: torch.Tensor | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    snapshot: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    for layer in cache.layers:
        if (
            layer.is_initialized
            and layer.keys is not None
            and layer.values is not None
        ):
            keys = layer.keys
            values = layer.values
            if indices is not None:
                keys = keys.index_select(0, indices)
                values = values.index_select(0, indices)
            snapshot.append((keys.clone(), values.clone()))
        else:
            snapshot.append(None)
    return snapshot


def cache_matches_snapshot(
    cache: DynamicCache,
    snapshot: list[tuple[torch.Tensor, torch.Tensor] | None],
    *,
    row_slice: slice | None = None,
    sequence_slice: slice | None = None,
) -> bool:
    for layer, expected in zip(cache.layers, snapshot):
        if expected is None:
            if layer.is_initialized:
                return False
            continue
        if layer.keys is None or layer.values is None:
            return False
        actual_keys = layer.keys
        actual_values = layer.values
        if row_slice is not None:
            actual_keys = actual_keys[row_slice]
            actual_values = actual_values[row_slice]
        if sequence_slice is not None:
            actual_keys = actual_keys[..., sequence_slice, :]
            actual_values = actual_values[..., sequence_slice, :]
        expected_keys, expected_values = expected
        if not torch.equal(actual_keys, expected_keys):
            return False
        if not torch.equal(actual_values, expected_values):
            return False
    return True


def merge_left_padded_waiting_cache(
    active_cache: DynamicCache,
    waiting_cache: DynamicCache,
    *,
    max_batch_capacity: int,
) -> tuple[int, tuple[int, ...]]:
    """
    Transactionally append waiting KV rows along batch dim 0.

    The waiting cache is physically left-padded with zero KV positions to the
    active cache length. Its 2-D attention mask (built by the caller) masks
    those positions. All validation and tensor preparation completes before
    the first active-cache assignment.
    """
    if not isinstance(active_cache, DynamicCache):
        raise TypeError(
            "active_cache must be a transformers.DynamicCache, "
            f"got {type(active_cache).__name__}"
        )
    if not isinstance(waiting_cache, DynamicCache):
        raise TypeError(
            "waiting_cache must be a transformers.DynamicCache, "
            f"got {type(waiting_cache).__name__}"
        )
    if active_cache is waiting_cache:
        raise ValueError("active_cache and waiting_cache must be distinct objects")
    if (
        isinstance(max_batch_capacity, bool)
        or not isinstance(max_batch_capacity, int)
        or max_batch_capacity <= 0
    ):
        raise ValueError(
            "max_batch_capacity must be a positive integer, "
            f"got {max_batch_capacity!r}"
        )

    active_layer_count = len(active_cache.layers)
    waiting_layer_count = len(waiting_cache.layers)
    if active_layer_count == 0:
        raise ValueError("active_cache has no cache layers")
    if active_layer_count != waiting_layer_count:
        raise ValueError(
            "Cache layer-count mismatch: "
            f"active={active_layer_count}, waiting={waiting_layer_count}"
        )

    active_length = active_cache.get_seq_length()
    waiting_length = waiting_cache.get_seq_length()
    if active_length <= 0:
        raise ValueError(
            f"active_cache sequence length must be positive, got {active_length}"
        )
    if waiting_length <= 0:
        raise ValueError(
            f"waiting_cache sequence length must be positive, got {waiting_length}"
        )
    left_padding = active_length - waiting_length
    if left_padding < 0:
        raise ValueError(
            "waiting_cache cannot be longer than active_cache: "
            f"active_length={active_length}, waiting_length={waiting_length}"
        )

    active_batch_size: int | None = None
    waiting_batch_size: int | None = None

    # Preflight every layer before allocating merged tensors.
    for layer_index, (active_layer, waiting_layer) in enumerate(
        zip(active_cache.layers, waiting_cache.layers)
    ):
        if not isinstance(active_layer, DynamicLayer):
            raise TypeError(
                f"Active cache layer {layer_index} must be DynamicLayer, "
                f"got {type(active_layer).__name__}"
            )
        if not isinstance(waiting_layer, DynamicLayer):
            raise TypeError(
                f"Waiting cache layer {layer_index} must be DynamicLayer, "
                f"got {type(waiting_layer).__name__}"
            )
        if not active_layer.is_initialized:
            raise ValueError(f"Active cache layer {layer_index} is not initialized")
        if not waiting_layer.is_initialized:
            raise ValueError(f"Waiting cache layer {layer_index} is not initialized")

        tensors = {
            "active keys": active_layer.keys,
            "active values": active_layer.values,
            "waiting keys": waiting_layer.keys,
            "waiting values": waiting_layer.values,
        }
        for tensor_name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"Layer {layer_index} {tensor_name} must be a tensor, "
                    f"got {type(tensor).__name__}"
                )
            if tensor.ndim != 4:
                raise ValueError(
                    f"Layer {layer_index} {tensor_name} must have rank 4 "
                    f"[batch, kv_heads, sequence, head_dim], got {tuple(tensor.shape)}"
                )

        active_keys = active_layer.keys
        active_values = active_layer.values
        waiting_keys = waiting_layer.keys
        waiting_values = waiting_layer.values

        if active_keys.shape[:3] != active_values.shape[:3]:
            raise ValueError(
                f"Active layer {layer_index} key/value leading dimensions differ: "
                f"keys={tuple(active_keys.shape)}, values={tuple(active_values.shape)}"
            )
        if waiting_keys.shape[:3] != waiting_values.shape[:3]:
            raise ValueError(
                f"Waiting layer {layer_index} key/value leading dimensions differ: "
                f"keys={tuple(waiting_keys.shape)}, values={tuple(waiting_values.shape)}"
            )
        if active_keys.shape[2] != active_length:
            raise ValueError(
                f"Active layer {layer_index} sequence length mismatch: "
                f"cache={active_length}, keys={active_keys.shape[2]}"
            )
        if waiting_keys.shape[2] != waiting_length:
            raise ValueError(
                f"Waiting layer {layer_index} sequence length mismatch: "
                f"cache={waiting_length}, keys={waiting_keys.shape[2]}"
            )

        layer_active_batch = int(active_keys.shape[0])
        layer_waiting_batch = int(waiting_keys.shape[0])
        if layer_active_batch <= 0:
            raise ValueError(
                f"Active layer {layer_index} has empty batch dimension"
            )
        if layer_waiting_batch <= 0:
            raise ValueError(
                f"Waiting layer {layer_index} has empty batch dimension"
            )
        if active_batch_size is None:
            active_batch_size = layer_active_batch
        elif layer_active_batch != active_batch_size:
            raise ValueError(
                f"Active cache batch mismatch at layer {layer_index}: "
                f"expected {active_batch_size}, got {layer_active_batch}"
            )
        if waiting_batch_size is None:
            waiting_batch_size = layer_waiting_batch
        elif layer_waiting_batch != waiting_batch_size:
            raise ValueError(
                f"Waiting cache batch mismatch at layer {layer_index}: "
                f"expected {waiting_batch_size}, got {layer_waiting_batch}"
            )

        if active_keys.shape[1] != waiting_keys.shape[1]:
            raise ValueError(
                f"Layer {layer_index} key KV-head mismatch: "
                f"active={active_keys.shape[1]}, waiting={waiting_keys.shape[1]}"
            )
        if active_values.shape[1] != waiting_values.shape[1]:
            raise ValueError(
                f"Layer {layer_index} value KV-head mismatch: "
                f"active={active_values.shape[1]}, waiting={waiting_values.shape[1]}"
            )
        if active_keys.shape[3] != waiting_keys.shape[3]:
            raise ValueError(
                f"Layer {layer_index} key head-dimension mismatch: "
                f"active={active_keys.shape[3]}, waiting={waiting_keys.shape[3]}"
            )
        if active_values.shape[3] != waiting_values.shape[3]:
            raise ValueError(
                f"Layer {layer_index} value head-dimension mismatch: "
                f"active={active_values.shape[3]}, waiting={waiting_values.shape[3]}"
            )
        if not (
            active_keys.dtype
            == active_values.dtype
            == waiting_keys.dtype
            == waiting_values.dtype
        ):
            raise ValueError(
                f"Layer {layer_index} dtype mismatch: "
                f"active keys={active_keys.dtype}, "
                f"active values={active_values.dtype}, "
                f"waiting keys={waiting_keys.dtype}, "
                f"waiting values={waiting_values.dtype}"
            )
        if not (
            active_keys.device
            == active_values.device
            == waiting_keys.device
            == waiting_values.device
        ):
            raise ValueError(
                f"Layer {layer_index} device mismatch: "
                f"active keys={active_keys.device}, "
                f"active values={active_values.device}, "
                f"waiting keys={waiting_keys.device}, "
                f"waiting values={waiting_values.device}"
            )

    if active_batch_size is None or waiting_batch_size is None:
        raise ValueError("Could not determine cache batch dimensions")
    merged_batch_size = active_batch_size + waiting_batch_size
    if merged_batch_size > max_batch_capacity:
        raise ValueError(
            "Admission exceeds maximum batch capacity: "
            f"active={active_batch_size}, waiting={waiting_batch_size}, "
            f"capacity={max_batch_capacity}"
        )

    # Prepare every merged tensor without modifying active_cache.
    prepared: list[
        tuple[DynamicLayer, torch.Tensor, torch.Tensor]
    ] = []
    aligned_shape: tuple[int, ...] | None = None
    for layer_index, (active_layer, waiting_layer) in enumerate(
        zip(active_cache.layers, waiting_cache.layers)
    ):
        active_keys = active_layer.keys
        active_values = active_layer.values
        waiting_keys = waiting_layer.keys
        waiting_values = waiting_layer.values
        if (
            active_keys is None
            or active_values is None
            or waiting_keys is None
            or waiting_values is None
        ):
            raise RuntimeError(
                f"Layer {layer_index} tensors disappeared after preflight"
            )

        padded_keys = F.pad(
            waiting_keys,
            (0, 0, left_padding, 0),
            mode="constant",
            value=0.0,
        )
        padded_values = F.pad(
            waiting_values,
            (0, 0, left_padding, 0),
            mode="constant",
            value=0.0,
        )
        if padded_keys.shape[2] != active_length:
            raise RuntimeError(
                f"Prepared waiting keys at layer {layer_index} have sequence "
                f"length {padded_keys.shape[2]}, expected {active_length}"
            )
        if padded_values.shape[2] != active_length:
            raise RuntimeError(
                f"Prepared waiting values at layer {layer_index} have sequence "
                f"length {padded_values.shape[2]}, expected {active_length}"
            )
        aligned_shape = tuple(padded_keys.shape)

        merged_keys = torch.cat([active_keys, padded_keys], dim=0)
        merged_values = torch.cat([active_values, padded_values], dim=0)
        expected_key_shape = (
            merged_batch_size,
            active_keys.shape[1],
            active_length,
            active_keys.shape[3],
        )
        expected_value_shape = (
            merged_batch_size,
            active_values.shape[1],
            active_length,
            active_values.shape[3],
        )
        if tuple(merged_keys.shape) != expected_key_shape:
            raise RuntimeError(
                f"Merged keys at layer {layer_index} have shape "
                f"{tuple(merged_keys.shape)}, expected {expected_key_shape}"
            )
        if tuple(merged_values.shape) != expected_value_shape:
            raise RuntimeError(
                f"Merged values at layer {layer_index} have shape "
                f"{tuple(merged_values.shape)}, expected {expected_value_shape}"
            )
        if merged_keys.dtype != active_keys.dtype:
            raise RuntimeError(
                f"Merged keys at layer {layer_index} changed dtype"
            )
        if merged_values.dtype != active_values.dtype:
            raise RuntimeError(
                f"Merged values at layer {layer_index} changed dtype"
            )
        if merged_keys.device != active_keys.device:
            raise RuntimeError(
                f"Merged keys at layer {layer_index} changed device"
            )
        if merged_values.device != active_values.device:
            raise RuntimeError(
                f"Merged values at layer {layer_index} changed device"
            )
        prepared.append((active_layer, merged_keys, merged_values))

    if aligned_shape is None:
        raise RuntimeError("No merged cache tensors were prepared")

    # Commit only after all potentially failing preparation succeeds. Rollback
    # protects against unexpected assignment or final-validation failures.
    originals = [
        (layer, layer.keys, layer.values)
        for layer, _, _ in prepared
    ]
    try:
        for layer, merged_keys, merged_values in prepared:
            layer.keys = merged_keys
            layer.values = merged_values

        for layer_index, (layer, merged_keys, merged_values) in enumerate(
            prepared
        ):
            if layer.keys is not merged_keys or layer.values is not merged_values:
                raise RuntimeError(
                    f"Layer {layer_index} did not retain committed tensors"
                )
            if layer.keys.shape[0] != merged_batch_size:
                raise RuntimeError(
                    f"Committed layer {layer_index} batch size is "
                    f"{layer.keys.shape[0]}, expected {merged_batch_size}"
                )
            if layer.keys.shape[2] != active_length:
                raise RuntimeError(
                    f"Committed layer {layer_index} sequence length is "
                    f"{layer.keys.shape[2]}, expected {active_length}"
                )
            if layer.values.shape[0] != merged_batch_size:
                raise RuntimeError(
                    f"Committed value layer {layer_index} batch size is "
                    f"{layer.values.shape[0]}, expected {merged_batch_size}"
                )
            if layer.values.shape[2] != active_length:
                raise RuntimeError(
                    f"Committed value layer {layer_index} sequence length is "
                    f"{layer.values.shape[2]}, expected {active_length}"
                )
    except BaseException:
        for layer, original_keys, original_values in originals:
            layer.keys = original_keys
            layer.values = original_values
        raise

    return left_padding, aligned_shape


def run_reference_generate(
    model,
    all_inputs: dict[str, torch.Tensor],
    generation_config: GenerationConfig,
) -> tuple[torch.Tensor, float]:
    prompt_width = all_inputs["input_ids"].shape[1]
    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=all_inputs["input_ids"],
            attention_mask=all_inputs["attention_mask"],
            generation_config=generation_config,
        )
    elapsed_s = time.perf_counter() - start
    generated = output_ids[:, prompt_width:]
    assert generated.shape == (len(PROMPTS), NEW_TOKENS)
    return generated, elapsed_s


def run_admission_decode(
    model,
    initial_inputs: dict[str, torch.Tensor],
    waiting_inputs: dict[str, torch.Tensor],
) -> AdmissionResult:
    prompt_width = initial_inputs["input_ids"].shape[1]
    active_request_ids = list(INITIAL_REQUEST_IDS)
    active_prompts = [PROMPTS[i] for i in active_request_ids]
    histories: list[list[int]] = [[] for _ in active_request_ids]
    attention_mask = initial_inputs["attention_mask"].clone()
    logical_next_positions = torch.full(
        (INITIAL_BATCH_SIZE,),
        prompt_width,
        dtype=torch.long,
        device=DEVICE,
    )

    active_cache = DynamicCache(config=model.config)
    total_forward_passes = 0
    decode_forward_passes = 0
    post_admission_forward_passes = 0
    initial_prefill_passes = 0
    waiting_prefill_passes = 0
    completed: dict[int, list[int]] = {}

    start = time.perf_counter()
    with torch.inference_mode():
        # Prefill the three initial requests exactly once.
        initial_position_ids = torch.arange(
            prompt_width, dtype=torch.long, device=DEVICE
        ).unsqueeze(0).expand(INITIAL_BATCH_SIZE, -1)
        outputs = model(
            input_ids=initial_inputs["input_ids"],
            attention_mask=attention_mask,
            position_ids=initial_position_ids,
            past_key_values=active_cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        total_forward_passes += 1
        initial_prefill_passes += 1
        active_cache = outputs.past_key_values
        assert isinstance(active_cache, DynamicCache)
        initial_cache_shape = first_kv_shape(active_cache)

        pending_next_tokens = torch.argmax(
            outputs.logits[:, -1, :], dim=-1
        )
        for row, token in enumerate(pending_next_tokens.tolist()):
            histories[row].append(token)

        # Decode tokens 2..5 for all three initial requests.
        while len(histories[0]) < REMOVE_AFTER_TOKENS:
            active_batch = len(active_request_ids)
            attention_mask = torch.cat(
                [
                    attention_mask,
                    attention_mask.new_ones((active_batch, 1)),
                ],
                dim=1,
            )
            outputs = model(
                input_ids=pending_next_tokens[:, None],
                attention_mask=attention_mask,
                position_ids=logical_next_positions[:, None],
                past_key_values=active_cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            total_forward_passes += 1
            decode_forward_passes += 1
            active_cache = outputs.past_key_values
            logical_next_positions += 1
            pending_next_tokens = torch.argmax(
                outputs.logits[:, -1, :], dim=-1
            )
            for row, token in enumerate(pending_next_tokens.tolist()):
                histories[row].append(token)

        # Remove active row 1. Token 5 remains pending and is sliced together
        # with every other per-request state item.
        keep_rows = torch.tensor([0, 2], dtype=torch.long, device=DEVICE)
        pre_removal_cache_shape = first_kv_shape(active_cache)
        survivor_before_removal = snapshot_cache(active_cache, keep_rows)
        removed_request_tokens = len(histories[REMOVED_ACTIVE_ROW])

        active_cache.batch_select_indices(keep_rows)
        active_request_ids = [
            request_id
            for row, request_id in enumerate(active_request_ids)
            if row != REMOVED_ACTIVE_ROW
        ]
        active_prompts = [
            prompt
            for row, prompt in enumerate(active_prompts)
            if row != REMOVED_ACTIVE_ROW
        ]
        histories = [
            history
            for row, history in enumerate(histories)
            if row != REMOVED_ACTIVE_ROW
        ]
        attention_mask = attention_mask.index_select(0, keep_rows)
        logical_next_positions = logical_next_positions.index_select(
            0, keep_rows
        )
        pending_next_tokens = pending_next_tokens.index_select(0, keep_rows)
        post_removal_cache_shape = first_kv_shape(active_cache)
        survivor_retained_after_removal = cache_matches_snapshot(
            active_cache, survivor_before_removal
        )

        assert post_removal_cache_shape[0] == 2
        assert post_removal_cache_shape[-2] == pre_removal_cache_shape[-2]
        assert survivor_retained_after_removal
        assert active_request_ids == [0, 2]
        assert all(len(history) == REMOVE_AFTER_TOKENS for history in histories)

        # Independently prefill the waiting request exactly once. The first
        # generated token comes from these prefill logits and remains pending:
        # it is not present in waiting_cache until the first joint decode tick.
        waiting_cache = DynamicCache(config=model.config)
        waiting_prompt_width = waiting_inputs["input_ids"].shape[1]
        waiting_position_ids = torch.arange(
            waiting_prompt_width, dtype=torch.long, device=DEVICE
        ).unsqueeze(0)
        waiting_outputs = model(
            input_ids=waiting_inputs["input_ids"],
            attention_mask=waiting_inputs["attention_mask"],
            position_ids=waiting_position_ids,
            past_key_values=waiting_cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        total_forward_passes += 1
        waiting_prefill_passes += 1
        waiting_cache = waiting_outputs.past_key_values
        assert isinstance(waiting_cache, DynamicCache)
        waiting_cache_shape = first_kv_shape(waiting_cache)
        waiting_cache_snapshot = snapshot_cache(waiting_cache)
        waiting_pending_token = torch.argmax(
            waiting_outputs.logits[:, -1, :], dim=-1
        )
        waiting_history = [int(waiting_pending_token.item())]
        waiting_logical_next_position = waiting_prompt_width

        # Merge the waiting cache after physically left-padding it. Existing
        # and waiting requests retain different logical next positions.
        survivors_before_admission = snapshot_cache(active_cache)
        survivors_count = cache_batch_size(active_cache)
        left_padding, aligned_waiting_cache_shape = (
            merge_left_padded_waiting_cache(
                active_cache,
                waiting_cache,
                max_batch_capacity=CAPACITY,
            )
        )
        merged_cache_shape = first_kv_shape(active_cache)

        survivor_retained_after_admission = cache_matches_snapshot(
            active_cache,
            survivors_before_admission,
            row_slice=slice(0, survivors_count),
        )
        waiting_retained_after_admission = cache_matches_snapshot(
            active_cache,
            waiting_cache_snapshot,
            row_slice=slice(survivors_count, survivors_count + 1),
            sequence_slice=slice(left_padding, None),
        )

        waiting_mask = F.pad(
            waiting_inputs["attention_mask"],
            (left_padding, 0),
            mode="constant",
            value=0,
        )
        attention_mask = torch.cat(
            [attention_mask, waiting_mask], dim=0
        )
        active_request_ids.append(WAITING_REQUEST_ID)
        active_prompts.append(PROMPTS[WAITING_REQUEST_ID])
        histories.append(waiting_history)
        logical_next_positions = torch.cat(
            [
                logical_next_positions,
                torch.tensor(
                    [waiting_logical_next_position],
                    dtype=torch.long,
                    device=DEVICE,
                ),
            ]
        )
        pending_next_tokens = torch.cat(
            [pending_next_tokens, waiting_pending_token]
        )

        assert merged_cache_shape[0] == CAPACITY
        assert merged_cache_shape[-2] == post_removal_cache_shape[-2]
        assert attention_mask.shape == (
            CAPACITY,
            merged_cache_shape[-2],
        )
        assert active_request_ids == [0, 2, 3]
        assert [len(history) for history in histories] == [5, 5, 1]
        assert logical_next_positions.tolist() == [39, 39, 35]
        assert survivor_retained_after_admission
        assert waiting_retained_after_admission
        assert initial_prefill_passes == 1
        assert waiting_prefill_passes == 1

        # Decode one token for every currently active row per iteration. Once
        # the two older requests reach 16, remove them; the admitted request
        # then uses the same loop with batch size 1 until it also reaches 16.
        while active_request_ids:
            active_batch = len(active_request_ids)
            attention_mask = torch.cat(
                [
                    attention_mask,
                    attention_mask.new_ones((active_batch, 1)),
                ],
                dim=1,
            )
            outputs = model(
                input_ids=pending_next_tokens[:, None],
                attention_mask=attention_mask,
                position_ids=logical_next_positions[:, None],
                past_key_values=active_cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            total_forward_passes += 1
            decode_forward_passes += 1
            post_admission_forward_passes += 1
            active_cache = outputs.past_key_values
            logical_next_positions += 1
            pending_next_tokens = torch.argmax(
                outputs.logits[:, -1, :], dim=-1
            )
            for row, token in enumerate(pending_next_tokens.tolist()):
                histories[row].append(token)

            finished_rows = [
                row
                for row, history in enumerate(histories)
                if len(history) == NEW_TOKENS
            ]
            for row in finished_rows:
                completed[active_request_ids[row]] = histories[row].copy()

            if finished_rows and len(finished_rows) < active_batch:
                keep = torch.tensor(
                    [
                        row
                        for row in range(active_batch)
                        if row not in finished_rows
                    ],
                    dtype=torch.long,
                    device=DEVICE,
                )
                active_cache.batch_select_indices(keep)
                active_request_ids = [
                    request_id
                    for row, request_id in enumerate(active_request_ids)
                    if row not in finished_rows
                ]
                active_prompts = [
                    prompt
                    for row, prompt in enumerate(active_prompts)
                    if row not in finished_rows
                ]
                histories = [
                    history
                    for row, history in enumerate(histories)
                    if row not in finished_rows
                ]
                attention_mask = attention_mask.index_select(0, keep)
                logical_next_positions = logical_next_positions.index_select(
                    0, keep
                )
                pending_next_tokens = pending_next_tokens.index_select(0, keep)
            elif len(finished_rows) == active_batch:
                active_request_ids.clear()
                active_prompts.clear()
                histories.clear()

    elapsed_s = time.perf_counter() - start
    final_cache_shape = first_kv_shape(active_cache)
    assert tuple(sorted(completed)) == EXPECTED_COMPLETED_IDS
    assert all(len(tokens) == NEW_TOKENS for tokens in completed.values())
    assert removed_request_tokens == REMOVE_AFTER_TOKENS
    assert initial_prefill_passes == 1
    assert waiting_prefill_passes == 1

    return AdmissionResult(
        completed_token_ids=completed,
        removed_request_tokens=removed_request_tokens,
        elapsed_s=elapsed_s,
        total_forward_passes=total_forward_passes,
        decode_forward_passes=decode_forward_passes,
        post_admission_forward_passes=post_admission_forward_passes,
        initial_prefill_passes=initial_prefill_passes,
        waiting_prefill_passes=waiting_prefill_passes,
        initial_cache_shape=initial_cache_shape,
        pre_removal_cache_shape=pre_removal_cache_shape,
        post_removal_cache_shape=post_removal_cache_shape,
        waiting_cache_shape=waiting_cache_shape,
        aligned_waiting_cache_shape=aligned_waiting_cache_shape,
        merged_cache_shape=merged_cache_shape,
        final_cache_shape=final_cache_shape,
        survivor_cache_retained_after_removal=(
            survivor_retained_after_removal
        ),
        survivor_cache_retained_after_admission=(
            survivor_retained_after_admission
        ),
        waiting_cache_retained_after_admission=(
            waiting_retained_after_admission
        ),
    )


def print_and_validate(
    reference_ids: torch.Tensor,
    reference_time_s: float,
    result: AdmissionResult,
) -> None:
    print("\n--- Phase 3 dynamic admission results ---")
    print(f"Reference generation time: {reference_time_s:.3f} s")
    print(f"Custom admission time:     {result.elapsed_s:.3f} s")
    print(f"Initial KV shape:           {result.initial_cache_shape}")
    print(f"Pre-removal KV shape:       {result.pre_removal_cache_shape}")
    print(f"Post-removal KV shape:      {result.post_removal_cache_shape}")
    print(f"Waiting prefill KV shape:   {result.waiting_cache_shape}")
    print(
        f"Aligned waiting KV shape:   {result.aligned_waiting_cache_shape}"
    )
    print(f"Merged KV shape:            {result.merged_cache_shape}")
    print(f"Final KV shape:             {result.final_cache_shape}")
    print(f"Total model forward passes: {result.total_forward_passes}")
    print(f"Decode forward passes:      {result.decode_forward_passes}")
    print(
        "Post-admission decode passes: "
        f"{result.post_admission_forward_passes}"
    )
    print(f"Initial prefill passes:     {result.initial_prefill_passes}")
    print(f"Waiting prefill passes:     {result.waiting_prefill_passes}")
    print(
        "Existing cache retained after removal: "
        f"{result.survivor_cache_retained_after_removal}"
    )
    print(
        "Existing cache retained after admission: "
        f"{result.survivor_cache_retained_after_admission}"
    )
    print(
        "Waiting cache retained after admission: "
        f"{result.waiting_cache_retained_after_admission}"
    )
    print(
        f"Removed request generated tokens: {result.removed_request_tokens}"
    )

    mismatch_counts: list[int] = []
    for request_id in EXPECTED_COMPLETED_IDS:
        actual = torch.tensor(
            result.completed_token_ids[request_id],
            dtype=torch.long,
            device=reference_ids.device,
        )
        equal_by_token = actual == reference_ids[request_id]
        mismatches = int((~equal_by_token).sum().item())
        mismatch_counts.append(mismatches)
        print(
            f"Request {request_id} ({PROMPTS[request_id]!r}): "
            f"tokens={actual.numel()}, "
            f"token-by-token equal={bool(equal_by_token.all())}, "
            f"mismatches={mismatches}"
        )

    maximum_mismatches = max(mismatch_counts)
    print(f"Maximum token mismatch count: {maximum_mismatches}")
    assert maximum_mismatches == 0, (
        "Parity failed; dynamically admitted batch differs from reference"
    )
    assert result.initial_prefill_passes == 1
    assert result.waiting_prefill_passes == 1
    assert result.survivor_cache_retained_after_removal
    assert result.survivor_cache_retained_after_admission
    assert result.waiting_cache_retained_after_admission
    print("PHASE 3 PARITY PASSED")


def main() -> None:
    print(
        f"Model: {MODEL_ID} | CPU FP32 | NUM_THREADS={NUM_THREADS} | "
        f"capacity={CAPACITY}"
    )
    tokenizer, model = load_tokenizer_and_model()
    token_lists, all_inputs = tokenize_prompts(tokenizer)
    initial_inputs = prepare_rows(
        tokenizer, token_lists, INITIAL_REQUEST_IDS
    )
    waiting_inputs = prepare_rows(
        tokenizer, token_lists, (WAITING_REQUEST_ID,)
    )
    print(f"Initial input shape: {tuple(initial_inputs['input_ids'].shape)}")
    print(f"Waiting input shape: {tuple(waiting_inputs['input_ids'].shape)}")

    reference_ids, reference_time_s = run_reference_generate(
        model,
        all_inputs,
        fixed_generation_config(tokenizer),
    )
    result = run_admission_decode(model, initial_inputs, waiting_inputs)
    print_and_validate(reference_ids, reference_time_s, result)


if __name__ == "__main__":
    main()
