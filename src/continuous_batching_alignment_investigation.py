"""
Targeted investigation of Phase 3 KV-cache alignment.

Compares the existing prefix-padding admission strategy with a suffix-gap
alternative across multiple active decode-ahead gaps, waiting prompt lengths,
and attention backends. Results are written to JSON under results/.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    GenerationConfig,
)
from transformers.cache_utils import DynamicLayer

from continuous_batching_phase3_admission import (
    merge_left_padded_waiting_cache,
)

NUM_THREADS = 1
torch.set_num_threads(NUM_THREADS)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cpu"
DTYPE = torch.float32
DECODE_AHEAD_GAPS = (0, 4, 16, 32)
REFERENCE_TOKENS = 8
LOGIT_ATOL = 1e-4
LOGIT_RTOL = 1e-5
RESULT_PATH = Path(
    "results/continuous_batching_alignment_investigation.json"
)

ACTIVE_PROMPT = "What is machine learning?"
WAITING_PROMPTS = (
    ("equal_35", "What is computer vision?"),
    ("short_32", "ML?"),
)

AlignmentStrategy = Literal["prefix", "suffix"]


@dataclass
class StepComparison:
    generated_step: int
    reference_top1: int
    joint_top1: int
    top1_equal: bool
    generated_token_equal: bool
    logits_allclose: bool
    maximum_absolute_logit_difference: float
    mean_absolute_logit_difference: float


@dataclass
class DecodeState:
    cache: DynamicCache
    attention_mask: torch.Tensor
    logical_next_position: int
    pending_token: torch.Tensor
    generated_ids: list[int]
    prefill_logits: torch.Tensor


def load_tokenizer_and_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


def tokenize_one(tokenizer, prompt: str) -> dict[str, torch.Tensor]:
    token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    batch = tokenizer.pad(
        {"input_ids": [token_ids]},
        padding=True,
        return_tensors="pt",
    )
    assert bool(torch.all(batch["attention_mask"] == 1))
    return {name: tensor.to(DEVICE) for name, tensor in batch.items()}


def generation_config(tokenizer, new_tokens: int) -> GenerationConfig:
    return GenerationConfig(
        max_new_tokens=new_tokens,
        min_new_tokens=new_tokens,
        do_sample=False,
        eos_token_id=[],
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=True,
    )


def independent_reference(
    model,
    tokenizer,
    inputs: dict[str, torch.Tensor],
    new_tokens: int,
) -> tuple[list[int], list[torch.Tensor], float]:
    prompt_width = inputs["input_ids"].shape[1]
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            generation_config=generation_config(tokenizer, new_tokens),
        )
    elapsed_s = time.perf_counter() - start
    generated = output.sequences[0, prompt_width:].tolist()
    logits = [step[0].detach().clone() for step in output.logits]
    assert len(generated) == new_tokens
    assert len(logits) == new_tokens
    return generated, logits, elapsed_s


def clone_cache(cache: DynamicCache, model_config) -> DynamicCache:
    data: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer in cache.layers:
        assert isinstance(layer, DynamicLayer), type(layer)
        assert layer.keys is not None and layer.values is not None
        data.append((layer.keys.clone(), layer.values.clone()))
    return DynamicCache(ddp_cache_data=data, config=model_config)


def first_kv_shape(cache: DynamicCache) -> tuple[int, ...]:
    for layer in cache.layers:
        if layer.keys is not None:
            return tuple(layer.keys.shape)
    raise AssertionError("Cache has no initialized layer")


def build_decode_state(
    model,
    inputs: dict[str, torch.Tensor],
    decode_ahead_gap: int,
) -> DecodeState:
    """
    Prefill once, then consume `decode_ahead_gap` generated tokens into KV.

    The returned pending token is generated but not yet present in the cache.
    Thus cache length = prompt length + decode_ahead_gap and generated token
    count = decode_ahead_gap + 1.
    """
    prompt_width = int(inputs["input_ids"].shape[1])
    attention_mask = inputs["attention_mask"].clone()
    cache = DynamicCache(config=model.config)
    position_ids = torch.arange(
        prompt_width, dtype=torch.long, device=DEVICE
    ).unsqueeze(0)

    with torch.inference_mode():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        cache = outputs.past_key_values
        assert isinstance(cache, DynamicCache)
        prefill_logits = outputs.logits[0, -1].detach().clone()
        pending = torch.argmax(prefill_logits, dim=-1).reshape(1)
        generated = [int(pending.item())]
        logical_next_position = prompt_width

        for _ in range(decode_ahead_gap):
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((1, 1))],
                dim=1,
            )
            outputs = model(
                input_ids=pending[:, None],
                attention_mask=attention_mask,
                position_ids=torch.tensor(
                    [[logical_next_position]],
                    dtype=torch.long,
                    device=DEVICE,
                ),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            cache = outputs.past_key_values
            logical_next_position += 1
            pending = torch.argmax(
                outputs.logits[0, -1], dim=-1
            ).reshape(1)
            generated.append(int(pending.item()))

    assert cache.get_seq_length() == prompt_width + decode_ahead_gap
    return DecodeState(
        cache=cache,
        attention_mask=attention_mask,
        logical_next_position=logical_next_position,
        pending_token=pending,
        generated_ids=generated,
        prefill_logits=prefill_logits,
    )


def merge_suffix_padded_waiting_cache(
    active_cache: DynamicCache,
    waiting_cache: DynamicCache,
) -> tuple[int, tuple[int, ...]]:
    """
    Investigation-only alternative: put masked gap slots after waiting prompt.

    Future generated KV is appended after these masked suffix slots. RoPE still
    uses the waiting request's logical positions.
    """
    gap = active_cache.get_seq_length() - waiting_cache.get_seq_length()
    assert gap >= 0
    aligned_shape: tuple[int, ...] | None = None
    for active_layer, waiting_layer in zip(
        active_cache.layers, waiting_cache.layers
    ):
        assert isinstance(active_layer, DynamicLayer)
        assert isinstance(waiting_layer, DynamicLayer)
        assert active_layer.keys is not None
        assert active_layer.values is not None
        assert waiting_layer.keys is not None
        assert waiting_layer.values is not None

        padded_keys = F.pad(
            waiting_layer.keys, (0, 0, 0, gap), value=0.0
        )
        padded_values = F.pad(
            waiting_layer.values, (0, 0, 0, gap), value=0.0
        )
        aligned_shape = tuple(padded_keys.shape)
        active_layer.keys = torch.cat(
            [active_layer.keys, padded_keys], dim=0
        )
        active_layer.values = torch.cat(
            [active_layer.values, padded_values], dim=0
        )
    assert aligned_shape is not None
    return gap, aligned_shape


def compare_logits(
    actual: torch.Tensor,
    reference: torch.Tensor,
    generated_step: int,
) -> StepComparison:
    actual_f32 = actual.float()
    reference_f32 = reference.float()
    difference = (actual_f32 - reference_f32).abs()
    actual_top1 = int(torch.argmax(actual_f32).item())
    reference_top1 = int(torch.argmax(reference_f32).item())
    return StepComparison(
        generated_step=generated_step,
        reference_top1=reference_top1,
        joint_top1=actual_top1,
        top1_equal=actual_top1 == reference_top1,
        generated_token_equal=actual_top1 == reference_top1,
        logits_allclose=bool(
            torch.allclose(
                actual_f32,
                reference_f32,
                atol=LOGIT_ATOL,
                rtol=LOGIT_RTOL,
            )
        ),
        maximum_absolute_logit_difference=float(difference.max().item()),
        mean_absolute_logit_difference=float(difference.mean().item()),
    )


def run_joint_scenario(
    model,
    active_base: DecodeState,
    waiting_base: DecodeState,
    active_reference_ids: list[int],
    active_reference_logits: list[torch.Tensor],
    waiting_reference_ids: list[int],
    waiting_reference_logits: list[torch.Tensor],
    strategy: AlignmentStrategy,
    gap: int,
    waiting_name: str,
) -> dict:
    active_cache = clone_cache(active_base.cache, model.config)
    waiting_cache = clone_cache(waiting_base.cache, model.config)
    active_mask = active_base.attention_mask.clone()
    waiting_mask = waiting_base.attention_mask.clone()

    active_shape_before = first_kv_shape(active_cache)
    waiting_shape_before = first_kv_shape(waiting_cache)
    if strategy == "prefix":
        physical_gap, aligned_waiting_shape = (
            merge_left_padded_waiting_cache(
                active_cache,
                waiting_cache,
                max_batch_capacity=2,
            )
        )
        waiting_mask = F.pad(waiting_mask, (physical_gap, 0), value=0)
    else:
        physical_gap, aligned_waiting_shape = (
            merge_suffix_padded_waiting_cache(active_cache, waiting_cache)
        )
        waiting_mask = F.pad(waiting_mask, (0, physical_gap), value=0)

    merged_shape = first_kv_shape(active_cache)
    attention_mask = torch.cat([active_mask, waiting_mask], dim=0)
    logical_positions = torch.tensor(
        [
            active_base.logical_next_position,
            waiting_base.logical_next_position,
        ],
        dtype=torch.long,
        device=DEVICE,
    )
    pending = torch.cat(
        [active_base.pending_token, waiting_base.pending_token], dim=0
    )

    waiting_generated = waiting_base.generated_ids.copy()
    active_generated = active_base.generated_ids.copy()
    waiting_steps = [
        compare_logits(
            waiting_base.prefill_logits,
            waiting_reference_logits[0],
            generated_step=1,
        )
    ]
    active_step_offset = len(active_generated)
    active_steps: list[StepComparison] = []

    with torch.inference_mode():
        # Waiting prefill already produced token 1. Generate tokens 2..N jointly.
        for waiting_step_index in range(1, REFERENCE_TOKENS):
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((2, 1))],
                dim=1,
            )
            outputs = model(
                input_ids=pending[:, None],
                attention_mask=attention_mask,
                position_ids=logical_positions[:, None],
                past_key_values=active_cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            active_cache = outputs.past_key_values
            actual_logits = outputs.logits[:, -1].detach()

            waiting_comparison = compare_logits(
                actual_logits[1],
                waiting_reference_logits[waiting_step_index],
                generated_step=waiting_step_index + 1,
            )
            waiting_steps.append(waiting_comparison)

            active_reference_index = (
                active_step_offset + waiting_step_index - 1
            )
            active_comparison = compare_logits(
                actual_logits[0],
                active_reference_logits[active_reference_index],
                generated_step=active_reference_index + 1,
            )
            active_steps.append(active_comparison)

            pending = torch.argmax(actual_logits, dim=-1)
            active_generated.append(int(pending[0].item()))
            waiting_generated.append(int(pending[1].item()))
            logical_positions += 1

    waiting_expected = waiting_reference_ids[:REFERENCE_TOKENS]
    active_expected = active_reference_ids[: len(active_generated)]
    waiting_token_match = waiting_generated == waiting_expected
    active_token_match = active_generated == active_expected
    first_waiting_token_divergence = next(
        (
            index + 1
            for index, (actual, expected) in enumerate(
                zip(waiting_generated, waiting_expected)
            )
            if actual != expected
        ),
        None,
    )
    first_logit_failure = next(
        (
            step.generated_step
            for step in waiting_steps
            if not step.logits_allclose
        ),
        None,
    )

    return {
        "decode_ahead_gap": gap,
        "waiting_prompt": waiting_name,
        "alignment_strategy": strategy,
        "active_cache_shape_before": active_shape_before,
        "waiting_cache_shape_before": waiting_shape_before,
        "aligned_waiting_cache_shape": aligned_waiting_shape,
        "merged_cache_shape": merged_shape,
        "physical_padding_slots": physical_gap,
        "active_next_logical_position": (
            active_base.logical_next_position
        ),
        "waiting_next_logical_position": (
            waiting_base.logical_next_position
        ),
        "initial_joint_attention_mask_shape": tuple(
            torch.cat([active_mask, waiting_mask], dim=0).shape
        ),
        "waiting_mask_zero_indices": (
            torch.nonzero(waiting_mask[0] == 0, as_tuple=False)
            .flatten()
            .tolist()
        ),
        "waiting_generated_ids": waiting_generated,
        "waiting_reference_ids": waiting_expected,
        "waiting_token_ids_match": waiting_token_match,
        "active_token_ids_match": active_token_match,
        "first_waiting_token_divergence": (
            first_waiting_token_divergence
        ),
        "first_waiting_logit_tolerance_failure": first_logit_failure,
        "all_waiting_top1_match": all(
            step.top1_equal for step in waiting_steps
        ),
        "all_waiting_logits_allclose": all(
            step.logits_allclose for step in waiting_steps
        ),
        "maximum_absolute_logit_difference": max(
            step.maximum_absolute_logit_difference
            for step in waiting_steps
        ),
        "mean_absolute_logit_difference": statistics.mean(
            step.mean_absolute_logit_difference for step in waiting_steps
        ),
        "waiting_step_comparisons": [
            asdict(step) for step in waiting_steps
        ],
        "active_step_comparisons": [
            asdict(step) for step in active_steps
        ],
    }


def run_backend(model, tokenizer, backend: str) -> dict:
    model.set_attn_implementation(backend)
    actual_backend = model.config._attn_implementation
    if actual_backend != backend:
        raise RuntimeError(
            f"Requested attention backend {backend!r}, got {actual_backend!r}"
        )

    active_inputs = tokenize_one(tokenizer, ACTIVE_PROMPT)
    waiting_inputs = {
        name: tokenize_one(tokenizer, prompt)
        for name, prompt in WAITING_PROMPTS
    }
    max_active_tokens = max(DECODE_AHEAD_GAPS) + REFERENCE_TOKENS
    active_reference_ids, active_reference_logits, active_reference_time = (
        independent_reference(
            model,
            tokenizer,
            active_inputs,
            max_active_tokens,
        )
    )
    waiting_references = {}
    for name, inputs in waiting_inputs.items():
        ids, logits, elapsed = independent_reference(
            model,
            tokenizer,
            inputs,
            REFERENCE_TOKENS,
        )
        waiting_references[name] = {
            "ids": ids,
            "logits": logits,
            "elapsed_s": elapsed,
        }

    active_states = {
        gap: build_decode_state(model, active_inputs, gap)
        for gap in DECODE_AHEAD_GAPS
    }
    for gap, state in active_states.items():
        assert state.generated_ids == active_reference_ids[: gap + 1], (
            f"Active state diverged before admission at gap {gap}"
        )
    waiting_states = {
        name: build_decode_state(model, inputs, 0)
        for name, inputs in waiting_inputs.items()
    }
    for name, state in waiting_states.items():
        assert state.generated_ids == waiting_references[name]["ids"][:1]

    scenarios = []
    for gap in DECODE_AHEAD_GAPS:
        for waiting_name, _ in WAITING_PROMPTS:
            for strategy in ("prefix", "suffix"):
                scenario = run_joint_scenario(
                    model=model,
                    active_base=active_states[gap],
                    waiting_base=waiting_states[waiting_name],
                    active_reference_ids=active_reference_ids,
                    active_reference_logits=active_reference_logits,
                    waiting_reference_ids=waiting_references[waiting_name][
                        "ids"
                    ],
                    waiting_reference_logits=waiting_references[
                        waiting_name
                    ]["logits"],
                    strategy=strategy,
                    gap=gap,
                    waiting_name=waiting_name,
                )
                scenarios.append(scenario)
                print(
                    f"  {backend} | gap={gap:2d} | {waiting_name:8s} | "
                    f"{strategy:6s} | tokens="
                    f"{scenario['waiting_token_ids_match']} | "
                    f"logits={scenario['all_waiting_logits_allclose']} | "
                    f"max_diff="
                    f"{scenario['maximum_absolute_logit_difference']:.3e}"
                )

    return {
        "attention_backend": actual_backend,
        "active_prompt_tokens": int(active_inputs["input_ids"].shape[1]),
        "waiting_prompt_tokens": {
            name: int(inputs["input_ids"].shape[1])
            for name, inputs in waiting_inputs.items()
        },
        "active_reference_generation_time_s": active_reference_time,
        "waiting_reference_generation_times_s": {
            name: reference["elapsed_s"]
            for name, reference in waiting_references.items()
        },
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
    }


def main() -> None:
    print(
        f"Model: {MODEL_ID} | CPU FP32 | NUM_THREADS={NUM_THREADS} | "
        f"Transformers={transformers.__version__}"
    )
    tokenizer, model = load_tokenizer_and_model()
    configured_backend = model.config._attn_implementation
    print(f"Initially configured attention backend: {configured_backend}")

    results = {
        "environment": {
            "model": MODEL_ID,
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "device": DEVICE,
            "dtype": str(DTYPE),
            "torch_threads": torch.get_num_threads(),
            "initial_attention_backend": configured_backend,
        },
        "method": {
            "decode_ahead_gaps": DECODE_AHEAD_GAPS,
            "generated_tokens_compared": REFERENCE_TOKENS,
            "logit_atol": LOGIT_ATOL,
            "logit_rtol": LOGIT_RTOL,
            "strategies": ["prefix", "suffix"],
        },
        "backends": [],
        "backend_failures": [],
    }

    for backend in ("sdpa", "eager"):
        print(f"\nRunning backend: {backend}")
        try:
            results["backends"].append(
                run_backend(model, tokenizer, backend)
            )
        except Exception as exc:
            results["backend_failures"].append(
                {
                    "attention_backend": backend,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            print(
                f"  Backend {backend} unavailable/incompatible: "
                f"{type(exc).__name__}: {exc}"
            )

    prefix_scenarios = [
        scenario
        for backend in results["backends"]
        for scenario in backend["scenarios"]
        if scenario["alignment_strategy"] == "prefix"
    ]
    suffix_scenarios = [
        scenario
        for backend in results["backends"]
        for scenario in backend["scenarios"]
        if scenario["alignment_strategy"] == "suffix"
    ]
    results["summary"] = {
        "executed_backend_count": len(results["backends"]),
        "prefix_scenario_count": len(prefix_scenarios),
        "prefix_all_token_parity": bool(prefix_scenarios)
        and all(s["waiting_token_ids_match"] for s in prefix_scenarios),
        "prefix_all_logits_allclose": bool(prefix_scenarios)
        and all(s["all_waiting_logits_allclose"] for s in prefix_scenarios),
        "prefix_maximum_absolute_logit_difference": max(
            (
                s["maximum_absolute_logit_difference"]
                for s in prefix_scenarios
            ),
            default=None,
        ),
        "suffix_scenario_count": len(suffix_scenarios),
        "suffix_all_token_parity": bool(suffix_scenarios)
        and all(s["waiting_token_ids_match"] for s in suffix_scenarios),
        "suffix_all_logits_allclose": bool(suffix_scenarios)
        and all(s["all_waiting_logits_allclose"] for s in suffix_scenarios),
        "suffix_maximum_absolute_logit_difference": max(
            (
                s["maximum_absolute_logit_difference"]
                for s in suffix_scenarios
            ),
            default=None,
        ),
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )
    print(f"\nResults saved to {RESULT_PATH.resolve()}")
    print(json.dumps(results["summary"], indent=2))

    if not results["summary"]["prefix_all_token_parity"]:
        raise SystemExit("Existing prefix strategy failed token parity")
    if not results["summary"]["prefix_all_logits_allclose"]:
        raise SystemExit(
            "Existing prefix strategy failed configured logit tolerance"
        )


if __name__ == "__main__":
    main()
