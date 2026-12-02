"""
Experiment 14, Phase 3.5: independent request lifecycle management.

Adds per-request max-new-token and EOS completion to the validated Phase 3
DynamicCache design. Initial prompts are left-padded for variable-length
batching while retaining per-request logical positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache, GenerationConfig

import continuous_batching_phase3_admission as phase3

NUM_THREADS = phase3.NUM_THREADS
torch.set_num_threads(NUM_THREADS)

MODEL_ID = phase3.MODEL_ID
DEVICE = phase3.DEVICE
DTYPE = phase3.DTYPE

CompletionReason = Literal[
    "eos",
    "max_new_tokens",
    "eos_and_max_new_tokens",
]


class AdmissionDeferredError(RuntimeError):
    """Admission can be retried after the active physical cache grows."""


@dataclass
class RequestState:
    request_id: str
    prompt: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    eos_token_ids: tuple[int, ...]
    generated_token_ids: list[int] = field(default_factory=list)
    completion_reason: CompletionReason | None = None
    logical_next_position: int | None = None
    pending_token: int | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if not self.prompt_token_ids:
            raise ValueError(
                f"Request {self.request_id!r} has no prompt tokens"
            )
        if (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens <= 0
        ):
            raise ValueError(
                f"Request {self.request_id!r} max_new_tokens must be "
                f"a positive integer, got {self.max_new_tokens!r}"
            )
        normalized_eos = tuple(
            sorted(set(int(token_id) for token_id in self.eos_token_ids))
        )
        if any(token_id < 0 for token_id in normalized_eos):
            raise ValueError(
                f"Request {self.request_id!r} has a negative EOS token ID"
            )
        self.eos_token_ids = normalized_eos

    @property
    def is_complete(self) -> bool:
        return self.completion_reason is not None

    @property
    def generated_count(self) -> int:
        return len(self.generated_token_ids)

    def record_selected_token(self, token_id: int) -> None:
        """Append one selected token, then evaluate EOS and max-token stopping."""
        if self.is_complete:
            raise RuntimeError(
                f"Cannot append a token to completed request {self.request_id!r}"
            )
        if self.generated_count >= self.max_new_tokens:
            raise RuntimeError(
                f"Request {self.request_id!r} already reached its token limit"
            )

        token_id = int(token_id)
        self.generated_token_ids.append(token_id)
        # The selected token remains pending until a later forward consumes it.
        self.pending_token = token_id

        eos_hit = token_id in self.eos_token_ids
        max_hit = self.generated_count == self.max_new_tokens
        if eos_hit and max_hit:
            self.completion_reason = "eos_and_max_new_tokens"
        elif eos_hit:
            self.completion_reason = "eos"
        elif max_hit:
            self.completion_reason = "max_new_tokens"


@dataclass
class ActiveBatch:
    requests: list[RequestState] = field(default_factory=list)
    cache: DynamicCache | None = None
    attention_mask: torch.Tensor | None = None

    @property
    def is_empty(self) -> bool:
        return not self.requests


def load_tokenizer_and_model():
    return phase3.load_tokenizer_and_model()


def create_request(
    tokenizer: AutoTokenizer,
    *,
    request_id: str,
    prompt: str,
    max_new_tokens: int,
    eos_token_ids: tuple[int, ...] | list[int] | None = None,
) -> RequestState:
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    if not isinstance(prompt_ids, list):
        raise TypeError("Chat-template tokenization did not return a list")
    if eos_token_ids is None:
        tokenizer_eos = tokenizer.eos_token_id
        if tokenizer_eos is None:
            normalized_eos: tuple[int, ...] = ()
        else:
            normalized_eos = (int(tokenizer_eos),)
    else:
        normalized_eos = tuple(int(token_id) for token_id in eos_token_ids)
    return RequestState(
        request_id=request_id,
        prompt=prompt,
        prompt_token_ids=tuple(int(token_id) for token_id in prompt_ids),
        max_new_tokens=max_new_tokens,
        eos_token_ids=normalized_eos,
    )


def _cache_batch_size(cache: DynamicCache) -> int:
    for layer in cache.layers:
        if layer.keys is not None:
            return int(layer.keys.shape[0])
    raise RuntimeError("DynamicCache has no initialized KV layer")


def validate_active_batch(batch: ActiveBatch) -> None:
    request_count = len(batch.requests)
    if request_count == 0:
        if batch.cache is not None:
            raise RuntimeError("Empty active batch retains a cache")
        if batch.attention_mask is not None:
            raise RuntimeError("Empty active batch retains an attention mask")
        return

    if batch.cache is None or batch.attention_mask is None:
        raise RuntimeError("Non-empty active batch lacks cache or attention mask")
    if _cache_batch_size(batch.cache) != request_count:
        raise RuntimeError("Active request count and cache batch size differ")
    if batch.attention_mask.shape[0] != request_count:
        raise RuntimeError("Active request count and attention-mask rows differ")
    if batch.attention_mask.shape[1] != batch.cache.get_seq_length():
        raise RuntimeError("Attention-mask width and cache sequence length differ")

    seen_ids: set[str] = set()
    for request in batch.requests:
        if request.request_id in seen_ids:
            raise RuntimeError(
                f"Duplicate active request ID {request.request_id!r}"
            )
        seen_ids.add(request.request_id)
        if request.is_complete:
            raise RuntimeError(
                f"Completed request {request.request_id!r} remains active"
            )
        if request.pending_token is None:
            raise RuntimeError(
                f"Active request {request.request_id!r} has no pending token"
            )
        if request.logical_next_position is None:
            raise RuntimeError(
                f"Active request {request.request_id!r} has no logical position"
            )


def _validate_new_request(
    request: RequestState,
    batch: ActiveBatch,
    completed: dict[str, RequestState],
) -> None:
    if (
        request.generated_token_ids
        or request.completion_reason is not None
        or request.logical_next_position is not None
        or request.pending_token is not None
    ):
        raise ValueError(
            f"Request {request.request_id!r} has already started generation"
        )
    if request.request_id in completed:
        raise ValueError(
            f"Request ID {request.request_id!r} is already completed"
        )
    if any(
        active.request_id == request.request_id
        for active in batch.requests
    ):
        raise ValueError(
            f"Request ID {request.request_id!r} is already active"
        )


def build_left_padded_prefill_tensors(
    requests: list[RequestState],
    *,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Build left-padded inputs, masks, and logical prefill position IDs."""
    if not requests:
        raise ValueError("At least one request is required for prefill batching")
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise TypeError(
            f"pad_token_id must be an integer, got {pad_token_id!r}"
        )
    if pad_token_id < 0:
        raise ValueError(
            f"pad_token_id must be non-negative, got {pad_token_id}"
        )

    prompt_lengths = [len(request.prompt_token_ids) for request in requests]
    prompt_width = max(prompt_lengths)
    padded_rows: list[list[int]] = []
    mask_rows: list[list[int]] = []
    for request, prompt_length in zip(requests, prompt_lengths):
        left_padding = prompt_width - prompt_length
        padded_rows.append(
            [pad_token_id] * left_padding + list(request.prompt_token_ids)
        )
        mask_rows.append([0] * left_padding + [1] * prompt_length)

    input_ids = torch.tensor(
        padded_rows, dtype=torch.long, device=DEVICE
    )
    attention_mask = torch.tensor(
        mask_rows, dtype=torch.long, device=DEVICE
    )
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids = position_ids.masked_fill(attention_mask == 0, 0)
    return input_ids, attention_mask, position_ids, prompt_lengths


def _prefill_requests(
    model,
    requests: list[RequestState],
) -> ActiveBatch:
    if not requests:
        return ActiveBatch()
    request_ids = [request.request_id for request in requests]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("Initial request IDs must be unique")

    pad_token_id = getattr(model.config, "pad_token_id", None)
    if pad_token_id is None:
        raise ValueError(
            "Model config has no pad_token_id for variable-length prefill"
        )
    input_ids, attention_mask, position_ids, prompt_lengths = (
        build_left_padded_prefill_tensors(
            requests,
            pad_token_id=int(pad_token_id),
        )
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
    if cache.get_seq_length() != input_ids.shape[1]:
        raise RuntimeError(
            "Prefill cache width does not match padded input width: "
            f"cache={cache.get_seq_length()}, input={input_ids.shape[1]}"
        )
    next_tokens = torch.argmax(outputs.logits[:, -1], dim=-1)
    for row, request in enumerate(requests):
        request.logical_next_position = prompt_lengths[row]
        request.record_selected_token(int(next_tokens[row].item()))
    return ActiveBatch(
        requests=requests.copy(),
        cache=cache,
        attention_mask=attention_mask,
    )


def remove_completed_requests(
    batch: ActiveBatch,
    completed: dict[str, RequestState],
) -> list[str]:
    """Remove all completed rows with one consistent cache/mask/state selection."""
    finished_rows = [
        row
        for row, request in enumerate(batch.requests)
        if request.is_complete
    ]
    if not finished_rows:
        validate_active_batch(batch)
        return []

    finished_ids = [batch.requests[row].request_id for row in finished_rows]
    for row in finished_rows:
        request = batch.requests[row]
        if request.request_id in completed:
            raise RuntimeError(
                f"Completed request ID {request.request_id!r} already exists"
            )
        # The final selected token remains pending and is not inserted into KV.
        if request.pending_token != request.generated_token_ids[-1]:
            raise RuntimeError(
                f"Completed request {request.request_id!r} lost its final "
                "pending token"
            )
        completed[request.request_id] = request

    if len(finished_rows) == len(batch.requests):
        batch.requests = []
        batch.cache = None
        batch.attention_mask = None
        validate_active_batch(batch)
        return finished_ids

    if batch.cache is None or batch.attention_mask is None:
        raise RuntimeError("Cannot remove rows from an incomplete active batch")
    finished_set = set(finished_rows)
    keep_rows_list = [
        row
        for row in range(len(batch.requests))
        if row not in finished_set
    ]
    keep_rows = torch.tensor(
        keep_rows_list, dtype=torch.long, device=DEVICE
    )
    batch.cache.batch_select_indices(keep_rows)
    batch.attention_mask = batch.attention_mask.index_select(0, keep_rows)
    batch.requests = [batch.requests[row] for row in keep_rows_list]
    validate_active_batch(batch)
    return finished_ids


def start_requests(
    model,
    requests: list[RequestState],
    completed: dict[str, RequestState],
) -> ActiveBatch:
    if completed:
        duplicate_ids = {
            request.request_id for request in requests
        }.intersection(completed)
        if duplicate_ids:
            raise ValueError(
                f"Initial request IDs already completed: {sorted(duplicate_ids)}"
            )
    batch = _prefill_requests(model, requests)
    remove_completed_requests(batch, completed)
    return batch


def decode_one_iteration(
    model,
    batch: ActiveBatch,
    completed: dict[str, RequestState],
) -> list[str]:
    validate_active_batch(batch)
    if batch.is_empty:
        return []
    if batch.cache is None or batch.attention_mask is None:
        raise RuntimeError("Active batch is missing decode state")

    pending_tokens = torch.tensor(
        [request.pending_token for request in batch.requests],
        dtype=torch.long,
        device=DEVICE,
    )
    logical_positions = torch.tensor(
        [request.logical_next_position for request in batch.requests],
        dtype=torch.long,
        device=DEVICE,
    )
    active_count = len(batch.requests)
    batch.attention_mask = torch.cat(
        [
            batch.attention_mask,
            batch.attention_mask.new_ones((active_count, 1)),
        ],
        dim=1,
    )

    with torch.inference_mode():
        outputs = model(
            input_ids=pending_tokens[:, None],
            attention_mask=batch.attention_mask,
            position_ids=logical_positions[:, None],
            past_key_values=batch.cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
    batch.cache = outputs.past_key_values
    if not isinstance(batch.cache, DynamicCache):
        raise TypeError(
            f"Expected DynamicCache, got {type(batch.cache).__name__}"
        )
    next_tokens = torch.argmax(outputs.logits[:, -1], dim=-1)
    for row, request in enumerate(batch.requests):
        if request.logical_next_position is None:
            raise RuntimeError("Active request has no logical position")
        request.logical_next_position += 1
        request.record_selected_token(int(next_tokens[row].item()))

    return remove_completed_requests(batch, completed)


def run_until_empty(
    model,
    batch: ActiveBatch,
    completed: dict[str, RequestState],
) -> None:
    while not batch.is_empty:
        decode_one_iteration(model, batch, completed)
    validate_active_batch(batch)


def _prefill_single(model, request: RequestState) -> ActiveBatch:
    return _prefill_requests(model, [request])


def _new_prefill_request(request: RequestState) -> RequestState:
    """Create pristine temporary state for transactional waiting prefill."""
    return RequestState(
        request_id=request.request_id,
        prompt=request.prompt,
        prompt_token_ids=request.prompt_token_ids,
        max_new_tokens=request.max_new_tokens,
        eos_token_ids=request.eos_token_ids,
    )


def _runtime_state_snapshot(
    request: RequestState,
) -> tuple[list[int], CompletionReason | None, int | None, int | None]:
    return (
        request.generated_token_ids,
        request.completion_reason,
        request.logical_next_position,
        request.pending_token,
    )


def _restore_runtime_state(
    request: RequestState,
    snapshot: tuple[
        list[int], CompletionReason | None, int | None, int | None
    ],
) -> None:
    (
        request.generated_token_ids,
        request.completion_reason,
        request.logical_next_position,
        request.pending_token,
    ) = snapshot


def _commit_runtime_state(
    destination: RequestState,
    source: RequestState,
) -> None:
    destination.generated_token_ids = source.generated_token_ids.copy()
    destination.completion_reason = source.completion_reason
    destination.logical_next_position = source.logical_next_position
    destination.pending_token = source.pending_token


def _validate_admission_capacity(
    batch: ActiveBatch,
    max_batch_capacity: int,
) -> None:
    if (
        isinstance(max_batch_capacity, bool)
        or not isinstance(max_batch_capacity, int)
        or max_batch_capacity <= 0
    ):
        raise ValueError(
            "max_batch_capacity must be a positive integer, "
            f"got {max_batch_capacity!r}"
        )
    if len(batch.requests) >= max_batch_capacity:
        raise ValueError(
            "Admission exceeds maximum batch capacity: "
            f"active={len(batch.requests)}, waiting=1, "
            f"capacity={max_batch_capacity}"
        )


def admit_request(
    model,
    batch: ActiveBatch,
    request: RequestState,
    completed: dict[str, RequestState],
    *,
    max_batch_capacity: int,
) -> Literal["admitted", "completed_during_prefill", "started_fresh"]:
    _validate_new_request(request, batch, completed)
    validate_active_batch(batch)
    _validate_admission_capacity(batch, max_batch_capacity)

    if not batch.is_empty:
        if batch.cache is None:
            raise RuntimeError("Non-empty active batch lacks a cache")
        active_length = batch.cache.get_seq_length()
        waiting_length = len(request.prompt_token_ids)
        if waiting_length > active_length:
            raise AdmissionDeferredError(
                "Waiting prompt cache would be longer than the active cache; "
                "retry after active decoding grows the physical cache: "
                f"active_length={active_length}, "
                f"waiting_length={waiting_length}"
            )

    temporary_request = _new_prefill_request(request)
    waiting_batch = _prefill_single(model, temporary_request)
    original_request_state = _runtime_state_snapshot(request)

    if temporary_request.is_complete:
        try:
            _commit_runtime_state(request, temporary_request)
            completed[request.request_id] = request
            # The temporary prompt-only cache is deliberately discarded.
            validate_active_batch(batch)
        except BaseException:
            completed.pop(request.request_id, None)
            _restore_runtime_state(request, original_request_state)
            raise
        return "completed_during_prefill"

    if batch.is_empty:
        if batch.cache is not None or batch.attention_mask is not None:
            raise RuntimeError("Empty batch contains stale decode state")
        original_requests = batch.requests
        original_cache = batch.cache
        original_mask = batch.attention_mask
        try:
            _commit_runtime_state(request, temporary_request)
            batch.requests = [request]
            batch.cache = waiting_batch.cache
            batch.attention_mask = waiting_batch.attention_mask
            validate_active_batch(batch)
        except BaseException:
            batch.requests = original_requests
            batch.cache = original_cache
            batch.attention_mask = original_mask
            _restore_runtime_state(request, original_request_state)
            raise
        return "started_fresh"

    if (
        batch.cache is None
        or batch.attention_mask is None
        or waiting_batch.cache is None
        or waiting_batch.attention_mask is None
    ):
        raise RuntimeError("Admission cache or mask is missing")

    active_length = batch.cache.get_seq_length()
    waiting_length = waiting_batch.cache.get_seq_length()
    prefix_padding = active_length - waiting_length
    if prefix_padding < 0:
        raise AdmissionDeferredError(
            "Waiting cache became longer than the active cache during prefill: "
            f"active_length={active_length}, waiting_length={waiting_length}"
        )
    padded_waiting_mask = F.pad(
        waiting_batch.attention_mask,
        (prefix_padding, 0),
        value=0,
    )
    prepared_attention_mask = torch.cat(
        [batch.attention_mask, padded_waiting_mask], dim=0
    )
    prepared_requests = [*batch.requests, temporary_request]

    original_requests = batch.requests
    original_mask = batch.attention_mask
    original_cache_tensors = [
        (layer, layer.keys, layer.values) for layer in batch.cache.layers
    ]
    try:
        committed_padding, _ = phase3.merge_left_padded_waiting_cache(
            batch.cache,
            waiting_batch.cache,
            max_batch_capacity=max_batch_capacity,
        )
        if committed_padding != prefix_padding:
            raise RuntimeError(
                "Cache and mask prefix-padding calculations differ"
            )

        batch.attention_mask = prepared_attention_mask
        batch.requests = prepared_requests
        validate_active_batch(batch)

        _commit_runtime_state(request, temporary_request)
        batch.requests[-1] = request
        validate_active_batch(batch)
    except BaseException:
        for layer, original_keys, original_values in original_cache_tensors:
            layer.keys = original_keys
            layer.values = original_values
        batch.attention_mask = original_mask
        batch.requests = original_requests
        _restore_runtime_state(request, original_request_state)
        raise
    return "admitted"


def generate_reference(
    model,
    tokenizer: AutoTokenizer,
    request: RequestState,
) -> list[int]:
    input_ids = torch.tensor(
        [list(request.prompt_token_ids)],
        dtype=torch.long,
        device=DEVICE,
    )
    attention_mask = torch.ones_like(input_ids)
    generation_config = GenerationConfig(
        max_new_tokens=request.max_new_tokens,
        do_sample=False,
        eos_token_id=list(request.eos_token_ids),
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
        )
    return output_ids[0, input_ids.shape[1] :].tolist()


def main() -> None:
    print(
        f"Model: {MODEL_ID} | CPU FP32 | NUM_THREADS={NUM_THREADS} | "
        "independent lifecycle"
    )
    tokenizer, model = load_tokenizer_and_model()
    requests = [
        create_request(
            tokenizer,
            request_id="A",
            prompt="?",
            max_new_tokens=1,
        ),
        create_request(
            tokenizer,
            request_id="B",
            prompt="What is artificial intelligence?",
            max_new_tokens=5,
        ),
        create_request(
            tokenizer,
            request_id="C",
            prompt="Explain quantum computing in one sentence.",
            max_new_tokens=16,
        ),
    ]
    references = {
        request.request_id: generate_reference(model, tokenizer, request)
        for request in requests
    }
    completed: dict[str, RequestState] = {}
    batch = start_requests(model, requests, completed)
    run_until_empty(model, batch, completed)

    print("\n--- Phase 3.5 lifecycle results ---")
    for request_id in ("A", "B", "C"):
        request = completed[request_id]
        matches = request.generated_token_ids == references[request_id]
        print(
            f"{request_id}: generated={request.generated_count} | "
            f"reason={request.completion_reason} | parity={matches}"
        )
        if not matches:
            raise AssertionError(
                f"Request {request_id} differs from model.generate()"
            )
    print("PHASE 3.5 PARITY PASSED")


if __name__ == "__main__":
    main()
