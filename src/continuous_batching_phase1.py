"""
Experiment 14, Phase 1: manual batched decoding parity with model.generate().

This is intentionally limited to a fixed batch of two equal-length prompts.
It proves batched prefill plus one-token incremental decoding with DynamicCache;
it does not implement admission, removal, cache merging, or a scheduler.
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
BATCH_SIZE = 2
NEW_TOKENS = 16

PROMPTS = (
    "What is machine learning?",
    "What is artificial intelligence?",
)


@dataclass
class DecodeResult:
    generated_token_ids: torch.Tensor
    elapsed_s: float
    forward_passes: int
    cache_type: str | None = None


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
    assert lengths[0] == lengths[1], (
        f"Phase 1 requires equal-length prompts, got {lengths}"
    )

    batch = tokenizer.pad(
        {"input_ids": token_lists},
        padding=True,
        return_tensors="pt",
    )
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[0] == BATCH_SIZE
    assert bool(torch.all(batch["attention_mask"] == 1)), (
        "Equal prompt lengths should require no padding in Phase 1"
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


def run_reference_generate(
    model,
    inputs: dict[str, torch.Tensor],
    generation_config: GenerationConfig,
) -> DecodeResult:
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
    return DecodeResult(generated, elapsed_s, forward_passes=NEW_TOKENS)


def run_custom_decode(
    model,
    inputs: dict[str, torch.Tensor],
) -> DecodeResult:
    """
    Prefill once, then reuse one DynamicCache for 15 one-token decode forwards.

    Transformers 5.23's native Llama forward no longer takes cache_position.
    DynamicCache derives its sequence length internally. We pass explicit
    position_ids and grow the 2-D attention mask exactly as generate() does.
    """
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"].clone()
    prompt_width = input_ids.shape[1]
    position_ids = torch.arange(
        prompt_width, dtype=torch.long, device=input_ids.device
    ).unsqueeze(0).expand(BATCH_SIZE, -1)

    cache = DynamicCache(config=model.config)
    generated_steps: list[torch.Tensor] = []
    forward_passes = 0

    start = time.perf_counter()
    with torch.inference_mode():
        # Prefill all requests together. Its final logits select output token 1.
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
        cache = outputs.past_key_values
        assert isinstance(cache, DynamicCache), type(cache)

        next_tokens = torch.argmax(outputs.logits[:, -1, :], dim=-1)
        generated_steps.append(next_tokens)

        # Each later forward consumes the token selected by the previous step.
        for _ in range(1, NEW_TOKENS):
            past_length = cache.get_seq_length()
            attention_mask = torch.cat(
                [
                    attention_mask,
                    attention_mask.new_ones((BATCH_SIZE, 1)),
                ],
                dim=1,
            )
            step_position_ids = torch.full(
                (BATCH_SIZE, 1),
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
            assert isinstance(cache, DynamicCache), type(cache)
            next_tokens = torch.argmax(outputs.logits[:, -1, :], dim=-1)
            generated_steps.append(next_tokens)

    elapsed_s = time.perf_counter() - start
    generated = torch.stack(generated_steps, dim=1)
    assert generated.shape == (BATCH_SIZE, NEW_TOKENS)
    assert forward_passes == NEW_TOKENS
    return DecodeResult(
        generated,
        elapsed_s,
        forward_passes,
        cache_type=type(cache).__name__,
    )


def print_comparison(
    reference: DecodeResult,
    custom: DecodeResult,
    prompt_token_count: int,
) -> None:
    print("\n--- Phase 1 parity results ---")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Equal input tokens per request: {prompt_token_count}")
    print(f"Generated tokens per request: {NEW_TOKENS}")
    print(f"Reference generation time: {reference.elapsed_s:.3f} s")
    print(f"Custom generation time:    {custom.elapsed_s:.3f} s")
    print(f"Custom forward passes:      {custom.forward_passes}")
    print(f"Returned cache type:        {custom.cache_type}")

    mismatch_counts: list[int] = []
    for row, prompt in enumerate(PROMPTS):
        equal_by_token = (
            reference.generated_token_ids[row]
            == custom.generated_token_ids[row]
        )
        mismatch_count = int((~equal_by_token).sum().item())
        mismatch_counts.append(mismatch_count)
        print(
            f"Request {row + 1} ({prompt!r}): "
            f"token-by-token equal={bool(equal_by_token.all())}, "
            f"mismatches={mismatch_count}"
        )

    maximum_mismatches = max(mismatch_counts)
    print(f"Maximum token mismatch count: {maximum_mismatches}")
    assert maximum_mismatches == 0, (
        "Parity failed; reference and custom token IDs differ"
    )
    print("PARITY PASSED")


def main() -> None:
    print(
        f"Model: {MODEL_ID} | CPU FP32 | NUM_THREADS={NUM_THREADS} | "
        f"batch={BATCH_SIZE}"
    )
    tokenizer, model = load_tokenizer_and_model()
    inputs = tokenize_equal_length_prompts(tokenizer)
    print(f"Input tensor shape: {tuple(inputs['input_ids'].shape)}")

    generation_config = fixed_generation_config(tokenizer)
    reference = run_reference_generate(model, inputs, generation_config)
    custom = run_custom_decode(model, inputs)
    print_comparison(reference, custom, inputs["input_ids"].shape[1])


if __name__ == "__main__":
    main()
