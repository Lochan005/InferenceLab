"""
FP32 vs dynamic INT8 quantization benchmark for SmolLM2-360M-Instruct on CPU.

Execution order: load FP32 → build INT8 → audit → smoke test → warm-up → measured trials.

Benchmark generations use a fixed length: exactly 64 new tokens per prompt, with EOS early
stopping disabled so FP32 and INT8 see the same decode depth.

Quantization uses torch.ao.quantization.quantize_dynamic (legacy torch.ao stack).
PyTorch migration guidance deprecates torch.ao.quantization in favor of TorchAO;
verify importability at runtime before conversion.

Run from project root:

    python src/quantization_benchmark.py
    python src/quantization_benchmark.py --single
"""

from __future__ import annotations

import argparse
import difflib
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import psutil
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.generation.streamers import BaseStreamer

try:
    from torch.ao.nn.quantized.dynamic.modules.linear import (
        Linear as DynamicQuantizedLinear,
    )
    from torch.ao.quantization import default_dynamic_qconfig, quantize_dynamic
except ImportError as exc:
    raise SystemExit(
        "torch.ao.quantization.quantize_dynamic is not available in this environment. "
        "Install a PyTorch build with CPU quantization support."
    ) from exc

# --- Configuration -----------------------------------------------------------

NUM_THREADS = 1
torch.set_num_threads(NUM_THREADS)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cpu"
DTYPE = torch.float32
MAX_NEW_TOKENS = 64
SMOKE_MAX_NEW_TOKENS = 8
# Fixed-length decode: always exactly max_new_tokens (no early EOS stop).
FIXED_NEW_TOKEN_COUNT = MAX_NEW_TOKENS

DEFAULT_PROMPT_A = "What is machine learning in one sentence?"
DEFAULT_PROMPT_B = "Why is the sky blue?"

EXPECTED_TRANSFORMER_LINEAR_COUNT = 224
EXPECTED_EXCLUDED_LINEAR_COUNT = 1
TRANSFORMER_LINEAR_PREFIX = "model.layers."
EXCLUDED_LM_HEAD_FQN = "lm_head"

WARMUP_ITERATIONS_PER_PRECISION = 2
MEASURED_TRIALS = 5

WARMUP_PRECISION_ORDER: tuple[Literal["fp32", "int8"], ...] = (
    "fp32",
    "int8",
    "int8",
    "fp32",
)

MEASURED_TRIAL_PRECISION_ORDER: tuple[
    tuple[Literal["fp32", "int8"], ...], ...
] = (
    ("fp32", "int8"),
    ("int8", "fp32"),
    ("fp32", "int8"),
    ("int8", "fp32"),
    ("fp32", "int8"),
)


@dataclass
class Fp32Fingerprint:
    """References to verify the original FP32 model is unchanged after INT8 build."""

    lm_head_weight_ptr: int
    embed_weight_ptr: int
    tied_storage_ptr: int
    lm_head_sample: torch.Tensor
    q_proj_weight_ptr: int
    q_proj_weight_sample: torch.Tensor


@dataclass
class QuantizationAudit:
    transformer_linear_fqns: list[str] = field(default_factory=list)
    converted_fqns: list[str] = field(default_factory=list)
    excluded_fqns: list[str] = field(default_factory=list)
    converted_count: int = 0
    excluded_count: int = 0


@dataclass
class ModelStorageEstimate:
    """Estimated model tensor storage (not equal to process RSS)."""

    fp32_tensor_storage_mb: float
    int8_tensor_storage_mb: float


@dataclass
class PromptRunMetrics:
    prompt_label: str
    generation_time_s: float
    input_tokens: int
    output_tokens: int
    tokens_per_second: float
    ttft_s: float | None
    tpot_s: float | None
    response_text: str
    output_token_ids: list[int]


@dataclass
class TrialRecord:
    trial_number: int
    precision: Literal["fp32", "int8"]
    prompt_runs: list[PromptRunMetrics]
    aggregate_throughput_tok_s: float
    combined_process_rss_mb: float


@dataclass
class PrecisionStatistics:
    precision: Literal["fp32", "int8"]
    generation_time_mean_s: float
    generation_time_median_s: float
    generation_time_pstdev_s: float
    throughput_mean_tok_s: float
    throughput_median_tok_s: float
    throughput_pstdev_tok_s: float
    ttft_mean_s: float | None
    ttft_median_s: float | None
    tpot_mean_s: float | None
    tpot_median_s: float | None


class TimingStreamer(BaseStreamer):
    """Token timing via generate() streamer (skip first put = prompt)."""

    def __init__(self) -> None:
        self._ignore_next_put = True
        self.token_timestamps: list[float] = []

    def put(self, value) -> None:
        if self._ignore_next_put:
            self._ignore_next_put = False
            return
        self.token_timestamps.append(time.perf_counter())

    def end(self) -> None:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare FP32 vs dynamic INT8 inference on CPU.",
    )
    parser.add_argument("--prompt-a", type=str, default=DEFAULT_PROMPT_A)
    parser.add_argument("--prompt-b", type=str, default=DEFAULT_PROMPT_B)
    parser.add_argument(
        "--single",
        action="store_true",
        help="One generation per precision per prompt (no warm-up or trials).",
    )
    return parser.parse_args()


def get_combined_process_rss_mb() -> float:
    """RSS for the whole process (both models resident during benchmark)."""
    rss_bytes = psutil.Process().memory_info().rss
    return rss_bytes / (1024 * 1024)


def bytes_to_mb(num_bytes: float) -> float:
    return num_bytes / (1024 * 1024)


def report_quantization_backend() -> tuple[str | None, list[str]]:
    engine = torch.backends.quantized.engine
    supported = list(torch.backends.quantized.supported_engines)
    print(f"Quantized backend engine: {engine!r}")
    print(f"Supported quantized engines: {supported}")
    return engine, supported


def print_deprecation_notice() -> None:
    separator = "-" * 60
    print(separator)
    print(
        "Quantization API: torch.ao.quantization is deprecated under current "
        "PyTorch migration guidance. TorchAO is the recommended migration "
        "direction for new work. This benchmark uses quantize_dynamic for "
        "compatibility with the installed CPU stack."
    )
    print(separator)


def load_tokenizer_and_fp32_model() -> tuple[AutoTokenizer, AutoModelForCausalLM, float]:
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE)
    model.to(DEVICE)
    model.eval()
    load_time_s = time.perf_counter() - load_start
    return tokenizer, model, load_time_s


def fingerprint_fp32_model(model: AutoModelForCausalLM) -> Fp32Fingerprint:
    embed = model.model.embed_tokens.weight
    lm_head = model.lm_head.weight
    q_proj = model.model.layers[0].self_attn.q_proj.weight
    return Fp32Fingerprint(
        lm_head_weight_ptr=lm_head.data_ptr(),
        embed_weight_ptr=embed.data_ptr(),
        tied_storage_ptr=embed.untyped_storage().data_ptr(),
        lm_head_sample=lm_head[0, :8].detach().clone(),
        q_proj_weight_ptr=q_proj.data_ptr(),
        q_proj_weight_sample=q_proj[0, :8].detach().clone(),
    )


def assert_fp32_unchanged(
    model: AutoModelForCausalLM,
    fingerprint: Fp32Fingerprint,
) -> None:
    embed = model.model.embed_tokens.weight
    lm_head = model.lm_head.weight
    assert lm_head.data_ptr() == fingerprint.lm_head_weight_ptr
    assert embed.data_ptr() == fingerprint.embed_weight_ptr
    assert torch.equal(lm_head[0, :8], fingerprint.lm_head_sample)
    q_proj = model.model.layers[0].self_attn.q_proj.weight
    assert q_proj.data_ptr() == fingerprint.q_proj_weight_ptr
    assert torch.equal(q_proj[0, :8], fingerprint.q_proj_weight_sample)


def verify_tied_embeddings(model: AutoModelForCausalLM, label: str) -> None:
    embed = model.model.embed_tokens.weight
    lm_head = model.lm_head.weight
    assert embed.data_ptr() == lm_head.data_ptr(), (
        f"{label}: embed_tokens and lm_head weights are not tied"
    )
    assert (
        embed.untyped_storage().data_ptr() == lm_head.untyped_storage().data_ptr()
    ), f"{label}: embed/lm_head do not share storage"


def is_target_transformer_linear(name: str, module: nn.Module) -> bool:
    return isinstance(module, nn.Linear) and name.startswith(TRANSFORMER_LINEAR_PREFIX)


def build_qconfig_spec(model: nn.Module) -> dict[str, Any]:
    qconfig_spec: dict[str, Any] = {}
    for name, module in model.named_modules():
        if is_target_transformer_linear(name, module):
            qconfig_spec[name] = default_dynamic_qconfig
    return qconfig_spec


def build_int8_model(
    fp32_model: AutoModelForCausalLM,
) -> tuple[AutoModelForCausalLM, float]:
    """quantize_dynamic with inplace=False; fp32_model is not mutated."""
    qconfig_spec = build_qconfig_spec(fp32_model)
    assert len(qconfig_spec) == EXPECTED_TRANSFORMER_LINEAR_COUNT

    convert_start = time.perf_counter()
    int8_model = quantize_dynamic(
        fp32_model,
        qconfig_spec,
        dtype=torch.qint8,
        inplace=False,
    )
    int8_model.eval()
    conversion_time_s = time.perf_counter() - convert_start
    return int8_model, conversion_time_s


def audit_quantized_model(
    fp32_model: AutoModelForCausalLM,
    int8_model: AutoModelForCausalLM,
) -> QuantizationAudit:
    transformer_fqns = sorted(
        name
        for name, module in fp32_model.named_modules()
        if is_target_transformer_linear(name, module)
    )
    assert len(transformer_fqns) == EXPECTED_TRANSFORMER_LINEAR_COUNT

    converted: list[str] = []
    excluded: list[str] = []

    for name, module in int8_model.named_modules():
        if name.startswith(TRANSFORMER_LINEAR_PREFIX) and isinstance(
            module, DynamicQuantizedLinear
        ):
            converted.append(name)
        elif name == EXCLUDED_LM_HEAD_FQN:
            assert isinstance(module, nn.Linear), (
                f"{EXCLUDED_LM_HEAD_FQN} must remain nn.Linear, got {type(module)}"
            )
            excluded.append(name)

    converted.sort()
    excluded.sort()

    assert len(converted) == EXPECTED_TRANSFORMER_LINEAR_COUNT
    assert len(excluded) == EXPECTED_EXCLUDED_LINEAR_COUNT
    assert set(converted) == set(transformer_fqns)

    for name, module in int8_model.named_modules():
        if name.startswith(TRANSFORMER_LINEAR_PREFIX) and isinstance(
            module, nn.Linear
        ):
            raise AssertionError(f"Unconverted transformer Linear: {name}")

    return QuantizationAudit(
        transformer_linear_fqns=transformer_fqns,
        converted_fqns=converted,
        excluded_fqns=excluded,
        converted_count=len(converted),
        excluded_count=len(excluded),
    )


def print_quantization_audit(audit: QuantizationAudit) -> None:
    separator = "=" * 60
    print(f"\n{separator}")
    print("QUANTIZATION LAYER AUDIT")
    print(separator)
    print(f"  Transformer Linear modules (targeted): {len(audit.transformer_linear_fqns)}")
    print(f"  Converted (dynamic INT8):            {audit.converted_count}")
    print(f"  Excluded (lm_head FP32):               {audit.excluded_count}")
    print(f"  Sample converted: {audit.converted_fqns[:3]}")
    print(f"  Excluded:         {audit.excluded_fqns}")
    print(separator)


def _iter_tensors(model: nn.Module):
    for module in model.modules():
        if isinstance(module, DynamicQuantizedLinear):
            yield module.weight()
            bias = module.bias()
            if bias is not None:
                yield bias
        elif isinstance(module, nn.Linear):
            yield module.weight
            if module.bias is not None:
                yield module.bias
    for param in model.parameters():
        yield param
    for buffer in model.buffers():
        yield buffer


def estimate_unique_storage_bytes(model: nn.Module) -> int:
    unique: dict[int, int] = {}
    for tensor in _iter_tensors(model):
        ptr = tensor.untyped_storage().data_ptr()
        nbytes = tensor.numel() * tensor.element_size()
        unique[ptr] = max(unique.get(ptr, 0), nbytes)
    return sum(unique.values())


def estimate_storage_for_models(
    fp32_model: AutoModelForCausalLM,
    int8_model: AutoModelForCausalLM,
) -> ModelStorageEstimate:
    return ModelStorageEstimate(
        fp32_tensor_storage_mb=bytes_to_mb(estimate_unique_storage_bytes(fp32_model)),
        int8_tensor_storage_mb=bytes_to_mb(estimate_unique_storage_bytes(int8_model)),
    )


def tokenize_chat_prompt(tokenizer: AutoTokenizer, user_prompt: str) -> list[int]:
    messages = [{"role": "user", "content": user_prompt}]
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    assert isinstance(token_ids, list)
    return token_ids


def prepare_single_prompt_inputs(
    tokenizer: AutoTokenizer,
    user_prompt: str,
) -> dict[str, torch.Tensor]:
    input_ids = tokenize_chat_prompt(tokenizer, user_prompt)
    batch = tokenizer.pad(
        {"input_ids": [input_ids]},
        padding=True,
        return_tensors="pt",
    )
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    return {
        "input_ids": batch["input_ids"].to(DEVICE),
        "attention_mask": batch["attention_mask"].to(DEVICE),
    }


def decode_new_tokens(
    tokenizer: AutoTokenizer,
    output_ids: torch.Tensor,
    input_length: int,
) -> str:
    new_token_ids = output_ids[0, input_length:]
    return tokenizer.decode(new_token_ids, skip_special_tokens=True)


def make_fixed_length_generation_config(max_new_tokens: int) -> GenerationConfig:
    """
    Fixed-length greedy decode for Transformers 5.x.

    min_new_tokens == max_new_tokens forces a full decode budget. eos_token_id=[]
    removes EOS stopping criteria so generation does not end early on end-of-sequence.
    """
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        min_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=[],
        use_cache=True,
    )


def run_generation(
    model: AutoModelForCausalLM,
    inputs: dict[str, torch.Tensor],
    *,
    max_new_tokens: int,
) -> tuple[torch.Tensor, float, int, float, list[float]]:
    input_length = inputs["input_ids"].shape[-1]
    streamer = TimingStreamer()
    gen_start = time.perf_counter()
    generation_config = make_fixed_length_generation_config(max_new_tokens)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            generation_config=generation_config,
            streamer=streamer,
        )
    generation_time_s = time.perf_counter() - gen_start

    output_tokens = int(output_ids.shape[-1] - input_length)
    assert output_tokens == max_new_tokens, (
        f"Expected exactly {max_new_tokens} new tokens, got {output_tokens}"
    )
    assert len(streamer.token_timestamps) == output_tokens, (
        f"Expected {output_tokens} streamer timestamps, "
        f"got {len(streamer.token_timestamps)}"
    )
    return (
        output_ids,
        generation_time_s,
        input_length,
        gen_start,
        streamer.token_timestamps,
    )


def extract_output_token_ids(output_ids: torch.Tensor, input_length: int) -> list[int]:
    new_ids = output_ids[0, input_length:]
    return new_ids.tolist()


def build_prompt_metrics(
    tokenizer: AutoTokenizer,
    output_ids: torch.Tensor,
    input_length: int,
    generation_time_s: float,
    gen_start: float,
    token_timestamps: list[float],
    prompt_label: str,
) -> PromptRunMetrics:
    output_token_ids = extract_output_token_ids(output_ids, input_length)
    output_tokens = len(output_token_ids)
    tokens_per_second = (
        output_tokens / generation_time_s if generation_time_s > 0 else 0.0
    )
    ttft_s = token_timestamps[0] - gen_start if token_timestamps else None
    tpot_s: float | None = None
    if output_tokens >= 2 and ttft_s is not None:
        tpot_s = (generation_time_s - ttft_s) / (output_tokens - 1)

    return PromptRunMetrics(
        prompt_label=prompt_label,
        generation_time_s=generation_time_s,
        input_tokens=input_length,
        output_tokens=output_tokens,
        tokens_per_second=tokens_per_second,
        ttft_s=ttft_s,
        tpot_s=tpot_s,
        response_text=decode_new_tokens(tokenizer, output_ids, input_length),
        output_token_ids=output_token_ids,
    )


def trial_aggregate_throughput(prompt_runs: list[PromptRunMetrics]) -> float:
    total_output_tokens = sum(run.output_tokens for run in prompt_runs)
    total_generation_time_s = sum(run.generation_time_s for run in prompt_runs)
    if total_generation_time_s <= 0:
        return 0.0
    return total_output_tokens / total_generation_time_s


def run_prompts_on_model(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[tuple[str, str]],
    *,
    max_new_tokens: int,
) -> list[PromptRunMetrics]:
    results: list[PromptRunMetrics] = []
    for label, text in prompts:
        inputs = prepare_single_prompt_inputs(tokenizer, text)
        (
            output_ids,
            generation_time_s,
            input_length,
            gen_start,
            token_timestamps,
        ) = run_generation(model, inputs, max_new_tokens=max_new_tokens)
        results.append(
            build_prompt_metrics(
                tokenizer,
                output_ids,
                input_length,
                generation_time_s,
                gen_start,
                token_timestamps,
                label,
            )
        )
    return results


def select_model(
    precision: Literal["fp32", "int8"],
    fp32_model: AutoModelForCausalLM,
    int8_model: AutoModelForCausalLM,
) -> AutoModelForCausalLM:
    return fp32_model if precision == "fp32" else int8_model


def run_smoke_test(
    tokenizer: AutoTokenizer,
    fp32_model: AutoModelForCausalLM,
    int8_model: AutoModelForCausalLM,
    fp32_fingerprint: Fp32Fingerprint,
    audit: QuantizationAudit,
    prompts: list[tuple[str, str]],
) -> None:
    assert audit.converted_count == EXPECTED_TRANSFORMER_LINEAR_COUNT
    assert audit.excluded_count == EXPECTED_EXCLUDED_LINEAR_COUNT

    smoke_prompt = prompts[0][1]
    inputs = prepare_single_prompt_inputs(tokenizer, smoke_prompt)

    smoke_config = make_fixed_length_generation_config(SMOKE_MAX_NEW_TOKENS)
    with torch.inference_mode():
        fp32_out = fp32_model.generate(**inputs, generation_config=smoke_config)
        int8_out = int8_model.generate(**inputs, generation_config=smoke_config)

    assert fp32_out.shape[0] == 1 and int8_out.shape[0] == 1
    smoke_in_len = inputs["input_ids"].shape[-1]
    assert fp32_out.shape[-1] - smoke_in_len == SMOKE_MAX_NEW_TOKENS
    assert int8_out.shape[-1] - smoke_in_len == SMOKE_MAX_NEW_TOKENS
    assert_fp32_unchanged(fp32_model, fp32_fingerprint)
    verify_tied_embeddings(fp32_model, "FP32")
    verify_tied_embeddings(int8_model, "INT8")
    print("INT8 smoke test passed (generation + use_cache=True, ties verified).")


def run_warmup(
    tokenizer: AutoTokenizer,
    fp32_model: AutoModelForCausalLM,
    int8_model: AutoModelForCausalLM,
    prompts: list[tuple[str, str]],
) -> None:
    for precision in WARMUP_PRECISION_ORDER:
        model = select_model(precision, fp32_model, int8_model)
        _ = run_prompts_on_model(model, tokenizer, prompts, max_new_tokens=MAX_NEW_TOKENS)


def run_measured_benchmark(
    tokenizer: AutoTokenizer,
    fp32_model: AutoModelForCausalLM,
    int8_model: AutoModelForCausalLM,
    prompts: list[tuple[str, str]],
) -> list[TrialRecord]:
    records: list[TrialRecord] = []
    assert len(MEASURED_TRIAL_PRECISION_ORDER) == MEASURED_TRIALS

    for trial_number, precision_order in enumerate(
        MEASURED_TRIAL_PRECISION_ORDER, start=1
    ):
        for precision in precision_order:
            model = select_model(precision, fp32_model, int8_model)
            prompt_runs = run_prompts_on_model(
                model,
                tokenizer,
                prompts,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            aggregate_throughput = trial_aggregate_throughput(prompt_runs)
            record = TrialRecord(
                trial_number=trial_number,
                precision=precision,
                prompt_runs=prompt_runs,
                aggregate_throughput_tok_s=aggregate_throughput,
                combined_process_rss_mb=get_combined_process_rss_mb(),
            )
            records.append(record)
            print_trial_record(record)

    return records


def print_trial_record(record: TrialRecord) -> None:
    for run in record.prompt_runs:
        ttft = f"{run.ttft_s:.3f} s" if run.ttft_s is not None else "N/A"
        tpot = f"{run.tpot_s:.3f} s" if run.tpot_s is not None else "N/A"
        print(
            f"  Trial {record.trial_number} — {record.precision} — "
            f"{run.prompt_label}: "
            f"gen {run.generation_time_s:.3f} s | "
            f"{run.output_tokens} tok | per-prompt {run.tokens_per_second:.2f} tok/s | "
            f"TTFT {ttft} | TPOT {tpot}"
        )
    print(
        f"  Trial {record.trial_number} — {record.precision} — trial aggregate: "
        f"{record.aggregate_throughput_tok_s:.2f} tok/s | "
        f"combined process RSS {record.combined_process_rss_mb:.1f} MB"
    )


def population_std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) >= 2 else 0.0


def _mean_optional(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.mean(present) if present else None


def _median_optional(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def compute_precision_statistics(
    precision: Literal["fp32", "int8"],
    records: list[TrialRecord],
) -> PrecisionStatistics:
    prompt_runs = [run for record in records for run in record.prompt_runs]
    gen_times = [run.generation_time_s for run in prompt_runs]
    trial_throughputs = [record.aggregate_throughput_tok_s for record in records]
    ttfts: list[float | None] = [run.ttft_s for run in prompt_runs]
    tpots: list[float | None] = [run.tpot_s for run in prompt_runs]

    return PrecisionStatistics(
        precision=precision,
        generation_time_mean_s=statistics.mean(gen_times),
        generation_time_median_s=statistics.median(gen_times),
        generation_time_pstdev_s=population_std(gen_times),
        throughput_mean_tok_s=statistics.mean(trial_throughputs),
        throughput_median_tok_s=statistics.median(trial_throughputs),
        throughput_pstdev_tok_s=population_std(trial_throughputs),
        ttft_mean_s=_mean_optional(ttfts),
        ttft_median_s=_median_optional(ttfts),
        tpot_mean_s=_mean_optional(tpots),
        tpot_median_s=_median_optional(tpots),
    )


def print_precision_statistics(stats: PrecisionStatistics, trial_count: int) -> None:
    label = "FP32" if stats.precision == "fp32" else "INT8 (dynamic)"
    print(f"\n  {label} ({trial_count} trial arms × 2 prompts)")
    print(
        f"    Generation time — mean: {stats.generation_time_mean_s:.3f} s | "
        f"median: {stats.generation_time_median_s:.3f} s | "
        f"population std dev: {stats.generation_time_pstdev_s:.3f} s"
    )
    print(
        f"    Trial aggregate throughput — mean: {stats.throughput_mean_tok_s:.2f} tok/s | "
        f"median: {stats.throughput_median_tok_s:.2f} tok/s | "
        f"population std dev: {stats.throughput_pstdev_tok_s:.2f} tok/s"
    )
    print("      (per-prompt throughput shown on each trial line above)")
    if stats.ttft_mean_s is not None:
        print(
            f"    TTFT           — mean: {stats.ttft_mean_s:.3f} s | "
            f"median: {stats.ttft_median_s:.3f} s"
        )
    if stats.tpot_mean_s is not None:
        print(
            f"    TPOT           — mean: {stats.tpot_mean_s:.3f} s | "
            f"median: {stats.tpot_median_s:.3f} s"
        )


def median_combined_rss_mb(records: list[TrialRecord]) -> float:
    if not records:
        return get_combined_process_rss_mb()
    values = [record.combined_process_rss_mb for record in records]
    return statistics.median(values)


def print_memory_section(
    storage: ModelStorageEstimate,
    records: list[TrialRecord],
) -> None:
    separator = "=" * 60
    print(f"\n{separator}")
    print("MEMORY REPORTING")
    print(separator)
    median_rss = median_combined_rss_mb(records)
    print(
        f"  Combined process RSS (median across measured trials): "
        f"{median_rss:.1f} MB"
    )
    print(
        "    Entire process memory while both models are resident — "
        "not FP32-only or INT8-only RSS."
    )
    print(
        "  Estimated model tensor storage (approximate; unique storages summed):"
    )
    print(
        f"    FP32 model: {storage.fp32_tensor_storage_mb:.1f} MB | "
        f"INT8 model: {storage.int8_tensor_storage_mb:.1f} MB"
    )
    print(
        "    May not fully capture opaque backend-packed parameter storage "
        "inside dynamic quantized modules."
    )
    print(separator)


def print_comparison_diagnostics(
    fp32_texts: dict[str, str],
    int8_texts: dict[str, str],
    fp32_token_ids: dict[str, list[int]],
    int8_token_ids: dict[str, list[int]],
) -> None:
    separator = "=" * 60
    print(f"\n{separator}")
    print("OUTPUT COMPARISON DIAGNOSTICS (not a formal quality score)")
    print(separator)
    for label in fp32_texts:
        fp32_text = fp32_texts[label]
        int8_text = int8_texts[label]
        exact_text = fp32_text == int8_text
        exact_generated_tokens = (
            fp32_token_ids.get(label) == int8_token_ids.get(label)
        )
        print(f"\n  Prompt: {label}")
        print(f"    Exact decoded text match:     {exact_text}")
        print(f"    Exact generated token match:  {exact_generated_tokens}")
        print(f"    FP32 response:     {fp32_text[:200]!r}{'...' if len(fp32_text) > 200 else ''}")
        print(f"    INT8 response:     {int8_text[:200]!r}{'...' if len(int8_text) > 200 else ''}")
        if not exact_text:
            diff = difflib.unified_diff(
                fp32_text.splitlines(),
                int8_text.splitlines(),
                fromfile="fp32",
                tofile="int8",
                lineterm="",
            )
            diff_lines = list(diff)[:12]
            if diff_lines:
                print("    Diff snippet:")
                for line in diff_lines:
                    print(f"      {line}")
    print(separator)


def print_benchmark_summary(
    fp32_stats: PrecisionStatistics,
    int8_stats: PrecisionStatistics,
    load_time_s: float,
    conversion_time_s: float,
    storage: ModelStorageEstimate,
    records: list[TrialRecord],
) -> None:
    separator = "=" * 60
    print(f"\n{separator}")
    print("BENCHMARK SUMMARY")
    print(separator)
    print(f"  Model load time (FP32):       {load_time_s:.3f} s")
    print(f"  Quantization conversion time: {conversion_time_s:.3f} s")
    print("  (Load and conversion excluded from generation statistics.)")

    fp32_records = [r for r in records if r.precision == "fp32"]
    int8_records = [r for r in records if r.precision == "int8"]
    print_precision_statistics(fp32_stats, len(fp32_records))
    print_precision_statistics(int8_stats, len(int8_records))

    improvement = (
        int8_stats.throughput_mean_tok_s / fp32_stats.throughput_mean_tok_s
        if fp32_stats.throughput_mean_tok_s > 0
        else 0.0
    )
    print(
        f"\n  INT8 / FP32 trial aggregate throughput (mean): {improvement:.3f}x"
    )

    print_memory_section(storage, records)
    print(separator)


def run_single_shot(
    tokenizer: AutoTokenizer,
    fp32_model: AutoModelForCausalLM,
    int8_model: AutoModelForCausalLM,
    prompts: list[tuple[str, str]],
) -> None:
    fp32_runs = run_prompts_on_model(
        fp32_model, tokenizer, prompts, max_new_tokens=MAX_NEW_TOKENS
    )
    int8_runs = run_prompts_on_model(
        int8_model, tokenizer, prompts, max_new_tokens=MAX_NEW_TOKENS
    )
    for run in fp32_runs:
        print(f"[FP32] {run.prompt_label}: {run.generation_time_s:.3f} s, {run.tokens_per_second:.2f} tok/s")
        print(run.response_text)
    for run in int8_runs:
        print(f"[INT8] {run.prompt_label}: {run.generation_time_s:.3f} s, {run.tokens_per_second:.2f} tok/s")
        print(run.response_text)
    print_comparison_diagnostics(
        {r.prompt_label: r.response_text for r in fp32_runs},
        {r.prompt_label: r.response_text for r in int8_runs},
        {r.prompt_label: r.output_token_ids for r in fp32_runs},
        {r.prompt_label: r.output_token_ids for r in int8_runs},
    )


def main() -> None:
    args = parse_args()
    prompts = [
        ("prompt_a", args.prompt_a.strip()),
        ("prompt_b", args.prompt_b.strip()),
    ]
    if not all(text for _, text in prompts):
        print("Both prompts must be non-empty.")
        return

    print_deprecation_notice()
    _ = quantize_dynamic  # import verified at module load

    print(
        f"\nModel: {MODEL_ID} | device: {DEVICE} | fixed new tokens: {FIXED_NEW_TOKEN_COUNT} "
        f"(EOS early stop disabled)"
    )
    report_quantization_backend()

    tokenizer, fp32_model, load_time_s = load_tokenizer_and_fp32_model()
    print(f"FP32 model load time: {load_time_s:.3f} s")
    fp32_fingerprint = fingerprint_fp32_model(fp32_model)
    verify_tied_embeddings(fp32_model, "FP32 (pre-quant)")

    int8_model, conversion_time_s = build_int8_model(fp32_model)
    print(f"INT8 conversion time: {conversion_time_s:.3f} s")

    assert_fp32_unchanged(fp32_model, fp32_fingerprint)

    audit = audit_quantized_model(fp32_model, int8_model)
    print_quantization_audit(audit)
    verify_tied_embeddings(int8_model, "INT8 (post-quant)")

    storage = estimate_storage_for_models(fp32_model, int8_model)

    run_smoke_test(tokenizer, fp32_model, int8_model, fp32_fingerprint, audit, prompts)

    if args.single:
        run_single_shot(tokenizer, fp32_model, int8_model, prompts)
        print_memory_section(storage, [])
        return

    print(
        f"\nWarm-up ({WARMUP_ITERATIONS_PER_PRECISION} per precision, discarded)..."
    )
    run_warmup(tokenizer, fp32_model, int8_model, prompts)
    print("Warm-up complete.")

    print("\nMeasured trials (alternating FP32 / INT8):")
    records = run_measured_benchmark(tokenizer, fp32_model, int8_model, prompts)

    fp32_records = [r for r in records if r.precision == "fp32"]
    int8_records = [r for r in records if r.precision == "int8"]
    fp32_stats = compute_precision_statistics("fp32", fp32_records)
    int8_stats = compute_precision_statistics("int8", int8_records)

    fp32_last: dict[str, str] = {}
    int8_last: dict[str, str] = {}
    fp32_last_ids: dict[str, list[int]] = {}
    int8_last_ids: dict[str, list[int]] = {}
    for record in fp32_records:
        for run in record.prompt_runs:
            fp32_last[run.prompt_label] = run.response_text
            fp32_last_ids[run.prompt_label] = run.output_token_ids
    for record in int8_records:
        for run in record.prompt_runs:
            int8_last[run.prompt_label] = run.response_text
            int8_last_ids[run.prompt_label] = run.output_token_ids

    print_comparison_diagnostics(
        fp32_last, int8_last, fp32_last_ids, int8_last_ids
    )
    print_benchmark_summary(
        fp32_stats,
        int8_stats,
        load_time_s,
        conversion_time_s,
        storage,
        records,
    )


if __name__ == "__main__":
    main()