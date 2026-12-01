"""
Static batching experiment: sequential batch-1 vs single batched generate (batch 2).

Compares two prompts run back-to-back against the same prompts in one padded batch.
CPU, FP32, greedy decoding, KV cache on.

Run from the project root:

    python src/batch_inference.py
    python src/batch_inference.py --prompt-a "..." --prompt-b "..."
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from typing import Literal

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# --- Configuration (aligned with first_inference.py) -------------------------

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cpu"
DTYPE = torch.float32
MAX_NEW_TOKENS = 64
BATCH_SIZE = 2
WARMUP_ITERATIONS_PER_MODE = 2
MEASURED_TRIALS = 5

DEFAULT_PROMPT_A = "What is machine learning in one sentence?"
DEFAULT_PROMPT_B = "Why is the sky blue?"

# Warm-up: 2 per mode — sequential, batched, batched, sequential.
WARMUP_MODE_ORDER: tuple[Literal["sequential", "batched"], ...] = (
    "sequential",
    "batched",
    "batched",
    "sequential",
)

# Measured trials alternate which mode runs first within each trial.
MEASURED_TRIAL_ORDER: tuple[tuple[Literal["sequential", "batched"], ...], ...] = (
    ("sequential", "batched"),
    ("batched", "sequential"),
    ("sequential", "batched"),
    ("batched", "sequential"),
    ("sequential", "batched"),
)


@dataclass
class ExperimentMetrics:
    """Results for one experiment arm (sequential or batched)."""

    mode: str
    generation_time_s: float
    total_output_tokens: int
    aggregate_tokens_per_second: float
    per_request_batch_completion_latency_s: list[float]
    per_request_output_tokens: list[int]
    ram_mb: float
    responses: list[str]


@dataclass
class TrialRecord:
    """Measured trial snapshot (warm-up runs are not recorded)."""

    trial_number: int
    mode: Literal["sequential", "batched"]
    generation_time_s: float
    total_output_tokens: int
    aggregate_tokens_per_second: float
    ram_mb: float


@dataclass
class ModeStatistics:
    """Mean, median, and population standard deviation for one mode."""

    mode: Literal["sequential", "batched"]
    generation_time_mean_s: float
    generation_time_median_s: float
    generation_time_pstdev_s: float
    throughput_mean_tok_s: float
    throughput_median_tok_s: float
    throughput_pstdev_tok_s: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare static batch-2 inference vs two sequential batch-1 runs.",
    )
    parser.add_argument(
        "--prompt-a",
        type=str,
        default=DEFAULT_PROMPT_A,
        help="First prompt (used in both sequential and batched runs).",
    )
    parser.add_argument(
        "--prompt-b",
        type=str,
        default=DEFAULT_PROMPT_B,
        help="Second prompt (used in both sequential and batched runs).",
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="Run one sequential and one batched experiment (no warm-up or trials).",
    )
    return parser.parse_args()


def get_process_ram_mb() -> float:
    """Resident set size (RSS) for this process, in megabytes."""
    rss_bytes = psutil.Process().memory_info().rss
    return rss_bytes / (1024 * 1024)


def load_tokenizer_and_model() -> tuple[AutoTokenizer, AutoModelForCausalLM, float]:
    """Load tokenizer and model on CPU in FP32. Returns load time in seconds."""
    load_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE)
    model.to(DEVICE)
    model.eval()

    load_time_s = time.perf_counter() - load_start
    return tokenizer, model, load_time_s


def tokenize_chat_prompt(tokenizer: AutoTokenizer, user_prompt: str) -> list[int]:
    """Apply the chat template and return token ids for one user message."""
    messages = [{"role": "user", "content": user_prompt}]
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    assert isinstance(token_ids, list)
    return token_ids


def prepare_single_inputs(
    tokenizer: AutoTokenizer,
    user_prompt: str,
) -> dict[str, torch.Tensor]:
    """Batch size 1: chat template, tensors on device."""
    input_ids = tokenize_chat_prompt(tokenizer, user_prompt)
    inputs = tokenizer.pad(
        {"input_ids": [input_ids]},
        padding=True,
        return_tensors="pt",
    )
    attention_mask = inputs["attention_mask"]
    assert attention_mask.shape == inputs["input_ids"].shape
    assert inputs["input_ids"].shape[0] == 1

    return {
        "input_ids": inputs["input_ids"].to(DEVICE),
        "attention_mask": attention_mask.to(DEVICE),
    }


def prepare_batched_inputs(
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> dict[str, torch.Tensor]:
    """Left-pad two chat prompts into one batch with attention masks."""
    assert len(prompts) == BATCH_SIZE

    tokenizer.padding_side = "left"
    id_lists = [tokenize_chat_prompt(tokenizer, prompt) for prompt in prompts]

    inputs = tokenizer.pad(
        {"input_ids": id_lists},
        padding=True,
        return_tensors="pt",
    )
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    assert input_ids.shape[0] == BATCH_SIZE
    assert attention_mask.shape == input_ids.shape

    return {
        "input_ids": input_ids.to(DEVICE),
        "attention_mask": attention_mask.to(DEVICE),
    }


def count_output_tokens(
    new_token_ids: torch.Tensor,
    *,
    eos_token_id: int,
    pad_token_id: int,
) -> int:
    """
    Count generated tokens up to and including the first EOS.

    Stops before any padding tokens that follow EOS (or trailing pads when no EOS).

    When pad_token_id equals eos_token_id (e.g. SmolLM2 im_end), only the EOS rule
    applies so the stop token is counted once; a separate pad check would swallow it.
    """
    assert new_token_ids.dim() == 1
    pad_equals_eos = pad_token_id == eos_token_id
    count = 0
    for token_id in new_token_ids.tolist():
        if not pad_equals_eos and token_id == pad_token_id:
            break
        count += 1
        if token_id == eos_token_id:
            break

    assert count <= new_token_ids.shape[0]
    assert count >= 0
    return count


def extract_new_token_slice(
    output_ids: torch.Tensor,
    batch_index: int,
    padded_input_width: int,
) -> torch.Tensor:
    """Slice completion tokens using the padded batch width (left-padded inputs)."""
    assert output_ids.dim() == 2
    assert batch_index < output_ids.shape[0]
    assert padded_input_width <= output_ids.shape[1]
    return output_ids[batch_index, padded_input_width:]


def decode_completion(
    tokenizer: AutoTokenizer,
    new_token_ids: torch.Tensor,
    num_tokens: int,
) -> str:
    """Decode only the counted completion tokens (excluding pad after EOS)."""
    assert num_tokens <= new_token_ids.shape[0]
    if num_tokens == 0:
        return ""
    return tokenizer.decode(new_token_ids[:num_tokens], skip_special_tokens=True)


def generate_once(
    model: AutoModelForCausalLM,
    inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, float]:
    """Greedy generate with KV cache; return outputs and wall time in seconds."""
    gen_start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
        )
    generation_time_s = time.perf_counter() - gen_start
    return output_ids, generation_time_s


def collect_outputs_for_batch(
    tokenizer: AutoTokenizer,
    output_ids: torch.Tensor,
    padded_input_width: int,
    *,
    expected_batch_size: int,
) -> tuple[list[int], list[str]]:
    """Per-row output token counts and decoded responses."""
    assert output_ids.shape[0] == expected_batch_size
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    assert eos_id is not None
    assert pad_id is not None

    token_counts: list[int] = []
    responses: list[str] = []

    for i in range(expected_batch_size):
        new_ids = extract_new_token_slice(output_ids, i, padded_input_width)
        count = count_output_tokens(new_ids, eos_token_id=eos_id, pad_token_id=pad_id)
        token_counts.append(count)
        responses.append(decode_completion(tokenizer, new_ids, count))

    assert len(token_counts) == expected_batch_size
    assert len(responses) == expected_batch_size
    return token_counts, responses


def run_sequential_experiment(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> ExperimentMetrics:
    """Two independent generate() calls; each call timed separately."""
    assert len(prompts) == 2

    latencies_s: list[float] = []
    all_output_ids: list[torch.Tensor] = []
    padded_widths: list[int] = []

    for prompt in prompts:
        inputs = prepare_single_inputs(tokenizer, prompt)
        padded_input_width = inputs["input_ids"].shape[1]
        output_ids, gen_time_s = generate_once(model, inputs)
        assert output_ids.shape[0] == 1
        assert output_ids.shape[1] >= padded_input_width

        latencies_s.append(gen_time_s)
        all_output_ids.append(output_ids)
        padded_widths.append(padded_input_width)

    generation_time_s = sum(latencies_s)

    per_request_output_tokens: list[int] = []
    responses: list[str] = []
    for output_ids, padded_input_width in zip(all_output_ids, padded_widths, strict=True):
        counts, resps = collect_outputs_for_batch(
            tokenizer,
            output_ids,
            padded_input_width,
            expected_batch_size=1,
        )
        per_request_output_tokens.extend(counts)
        responses.extend(resps)

    total_output_tokens = sum(per_request_output_tokens)
    aggregate_tps = (
        total_output_tokens / generation_time_s if generation_time_s > 0 else 0.0
    )

    return ExperimentMetrics(
        mode="sequential (batch size 1 × 2 calls)",
        generation_time_s=generation_time_s,
        total_output_tokens=total_output_tokens,
        aggregate_tokens_per_second=aggregate_tps,
        per_request_batch_completion_latency_s=latencies_s,
        per_request_output_tokens=per_request_output_tokens,
        ram_mb=get_process_ram_mb(),
        responses=responses,
    )


def trial_snapshot(
    trial_number: int,
    mode: Literal["sequential", "batched"],
    metrics: ExperimentMetrics,
) -> TrialRecord:
    """Extract benchmark fields from a full experiment run."""
    return TrialRecord(
        trial_number=trial_number,
        mode=mode,
        generation_time_s=metrics.generation_time_s,
        total_output_tokens=metrics.total_output_tokens,
        aggregate_tokens_per_second=metrics.aggregate_tokens_per_second,
        ram_mb=metrics.ram_mb,
    )


def run_experiment_for_mode(
    mode: Literal["sequential", "batched"],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> ExperimentMetrics:
    if mode == "sequential":
        return run_sequential_experiment(model, tokenizer, prompts)
    return run_batched_experiment(model, tokenizer, prompts)


def run_warmup_passes(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> None:
    """Warm-up runs for both modes; results are discarded."""
    for mode in WARMUP_MODE_ORDER:
        _ = run_experiment_for_mode(mode, model, tokenizer, prompts)


def run_measured_benchmark(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> tuple[
    list[TrialRecord],
    list[TrialRecord],
    ExperimentMetrics | None,
    ExperimentMetrics | None,
]:
    """Run measured trials with alternating within-trial order."""
    sequential_records: list[TrialRecord] = []
    batched_records: list[TrialRecord] = []
    sample_sequential: ExperimentMetrics | None = None
    sample_batched: ExperimentMetrics | None = None

    assert len(MEASURED_TRIAL_ORDER) == MEASURED_TRIALS

    for trial_number, mode_order in enumerate(MEASURED_TRIAL_ORDER, start=1):
        for mode in mode_order:
            metrics = run_experiment_for_mode(mode, model, tokenizer, prompts)
            record = trial_snapshot(trial_number, mode, metrics)
            if mode == "sequential":
                sequential_records.append(record)
                if sample_sequential is None:
                    sample_sequential = metrics
            else:
                batched_records.append(record)
                if sample_batched is None:
                    sample_batched = metrics
            print_trial_line(record)

    assert len(sequential_records) == MEASURED_TRIALS
    assert len(batched_records) == MEASURED_TRIALS
    return sequential_records, batched_records, sample_sequential, sample_batched


def population_std(values: list[float]) -> float:
    """Population standard deviation (division by n)."""
    if len(values) < 2:
        return 0.0
    return statistics.pstdev(values)


def compute_mode_statistics(
    mode: Literal["sequential", "batched"],
    records: list[TrialRecord],
) -> ModeStatistics:
    gen_times = [r.generation_time_s for r in records]
    throughputs = [r.aggregate_tokens_per_second for r in records]

    return ModeStatistics(
        mode=mode,
        generation_time_mean_s=statistics.mean(gen_times),
        generation_time_median_s=statistics.median(gen_times),
        generation_time_pstdev_s=population_std(gen_times),
        throughput_mean_tok_s=statistics.mean(throughputs),
        throughput_median_tok_s=statistics.median(throughputs),
        throughput_pstdev_tok_s=population_std(throughputs),
    )


def print_trial_line(record: TrialRecord) -> None:
    mode_label = "sequential" if record.mode == "sequential" else "batched"
    print(
        f"  Trial {record.trial_number} — {mode_label}: "
        f"gen {record.generation_time_s:.3f} s | "
        f"{record.total_output_tokens} tokens | "
        f"{record.aggregate_tokens_per_second:.2f} tok/s | "
        f"RSS {record.ram_mb:.1f} MB"
    )


def print_mode_statistics(stats: ModeStatistics) -> None:
    mode_label = (
        "SEQUENTIAL" if stats.mode == "sequential" else f"BATCHED (batch size {BATCH_SIZE})"
    )
    print(f"\n  {mode_label} ({MEASURED_TRIALS} measured trials)")
    print(
        f"    Generation time — mean: {stats.generation_time_mean_s:.3f} s | "
        f"median: {stats.generation_time_median_s:.3f} s | "
        f"population std dev: {stats.generation_time_pstdev_s:.3f} s"
    )
    print(
        f"    Throughput     — mean: {stats.throughput_mean_tok_s:.2f} tok/s | "
        f"median: {stats.throughput_median_tok_s:.2f} tok/s | "
        f"population std dev: {stats.throughput_pstdev_tok_s:.2f} tok/s"
    )


def print_benchmark_summary(
    seq_stats: ModeStatistics,
    bat_stats: ModeStatistics,
) -> None:
    separator = "=" * 60
    print(f"\n{separator}")
    print("BENCHMARK SUMMARY")
    print(separator)
    print_mode_statistics(seq_stats)
    print_mode_statistics(bat_stats)

    throughput_improvement = (
        bat_stats.throughput_mean_tok_s / seq_stats.throughput_mean_tok_s
        if seq_stats.throughput_mean_tok_s > 0
        else 0.0
    )
    time_ratio = (
        bat_stats.generation_time_mean_s / seq_stats.generation_time_mean_s
        if seq_stats.generation_time_mean_s > 0
        else 0.0
    )

    print(f"\n  Batching improvement (mean throughput ratio): {throughput_improvement:.3f}x")
    print(f"  Mean generation time ratio (batched / sequential): {time_ratio:.3f}x")
    print(
        "  Note: batched per-request latency is batch completion latency "
        "(full batch wall time for each request)."
    )
    print(separator)


def run_single_shot_benchmark(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> None:
    """One sequential and one batched run (legacy quick path)."""
    print("\nRunning sequential experiment...")
    seq_metrics = run_sequential_experiment(model, tokenizer, prompts)
    print_experiment("SEQUENTIAL EXPERIMENT", seq_metrics, prompts)

    print("\nRunning batched experiment...")
    bat_metrics = run_batched_experiment(model, tokenizer, prompts)
    print_experiment("BATCHED EXPERIMENT", bat_metrics, prompts)

    print_comparison(seq_metrics, bat_metrics)


def run_batched_experiment(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> ExperimentMetrics:
    """Single batched generate() for both prompts."""
    inputs = prepare_batched_inputs(tokenizer, prompts)
    padded_input_width = inputs["input_ids"].shape[1]

    output_ids, generation_time_s = generate_once(model, inputs)
    assert output_ids.shape[0] == BATCH_SIZE

    per_request_output_tokens, responses = collect_outputs_for_batch(
        tokenizer,
        output_ids,
        padded_input_width,
        expected_batch_size=BATCH_SIZE,
    )

    total_output_tokens = sum(per_request_output_tokens)
    aggregate_tps = (
        total_output_tokens / generation_time_s if generation_time_s > 0 else 0.0
    )

    # Each request waits for the full batched generate() call to finish.
    batch_completion_latency_s = [generation_time_s, generation_time_s]

    return ExperimentMetrics(
        mode=f"static batch (batch size {BATCH_SIZE})",
        generation_time_s=generation_time_s,
        total_output_tokens=total_output_tokens,
        aggregate_tokens_per_second=aggregate_tps,
        per_request_batch_completion_latency_s=batch_completion_latency_s,
        per_request_output_tokens=per_request_output_tokens,
        ram_mb=get_process_ram_mb(),
        responses=responses,
    )


def print_experiment(label: str, metrics: ExperimentMetrics, prompts: list[str]) -> None:
    separator = "=" * 60
    print(f"\n{separator}")
    print(label)
    print(separator)
    print(f"Mode: {metrics.mode}")

    for idx, (prompt, response) in enumerate(zip(prompts, metrics.responses, strict=True)):
        print(f"\n--- Request {idx + 1} ---")
        print(f"Prompt:   {prompt}")
        print(f"Response: {response}")

    print(f"\n--- Metrics ---")
    print(f"  Total generation time:           {metrics.generation_time_s:.3f} s")
    print(f"  Total output tokens:             {metrics.total_output_tokens}")
    print(
        f"  Aggregate output tokens/sec:     "
        f"{metrics.aggregate_tokens_per_second:.2f}"
    )
    is_batched = "batch size 2" in metrics.mode
    for idx, (latency, out_tok) in enumerate(
        zip(
            metrics.per_request_batch_completion_latency_s,
            metrics.per_request_output_tokens,
            strict=True,
        ),
        start=1,
    ):
        if is_batched:
            latency_label = "batch completion latency"
        else:
            latency_label = "generation latency"
        print(
            f"  Request {idx} {latency_label}: {latency:.3f} s "
            f"(output tokens: {out_tok})"
        )
    print(f"  Process RAM (RSS):               {metrics.ram_mb:.1f} MB")
    print(separator)


def print_comparison(seq: ExperimentMetrics, bat: ExperimentMetrics) -> None:
    separator = "=" * 60
    print(f"\n{separator}")
    print("COMPARISON (same prompts, load time excluded from generation)")
    print(separator)
    speedup = (
        bat.aggregate_tokens_per_second / seq.aggregate_tokens_per_second
        if seq.aggregate_tokens_per_second > 0
        else 0.0
    )
    time_ratio = (
        bat.generation_time_s / seq.generation_time_s if seq.generation_time_s > 0 else 0.0
    )
    print(
        f"  Sequential aggregate tok/s:      {seq.aggregate_tokens_per_second:.2f}"
    )
    print(
        f"  Batched aggregate tok/s:         {bat.aggregate_tokens_per_second:.2f}"
    )
    print(f"  Batched / sequential throughput: {speedup:.3f}x")
    print(f"  Batched / sequential wall time:  {time_ratio:.3f}x")
    print(
        "  Note: batched per-request latency is batch completion latency "
        "(full batch wall time for each request)."
    )
    print(separator)


def main() -> None:
    args = parse_args()
    prompts = [args.prompt_a.strip(), args.prompt_b.strip()]
    if not all(prompts):
        print("Both prompts must be non-empty.")
        return

    print(f"Model: {MODEL_ID}")
    print(f"Device: {DEVICE} | dtype: FP32 | max new tokens: {MAX_NEW_TOKENS}")

    print("\nLoading tokenizer and model (not included in generation timing)...")
    tokenizer, model, load_time_s = load_tokenizer_and_model()
    print(f"Model loaded in {load_time_s:.3f} s")

    if args.single:
        run_single_shot_benchmark(model, tokenizer, prompts)
        return

    print(
        f"\nBenchmark: {WARMUP_ITERATIONS_PER_MODE} warm-up runs per mode "
        f"({len(WARMUP_MODE_ORDER)} total), then {MEASURED_TRIALS} measured trials per mode."
    )
    print("Warm-up order: sequential → batched → batched → sequential")

    print("\nWarm-up (results discarded)...")
    run_warmup_passes(model, tokenizer, prompts)
    print("Warm-up complete.")

    print("\nMeasured trials:")
    seq_records, bat_records, sample_seq, sample_bat = run_measured_benchmark(
        model, tokenizer, prompts
    )

    if sample_seq is not None:
        print_experiment(
            "SAMPLE OUTPUT (from measured trial 1, sequential)",
            sample_seq,
            prompts,
        )
    if sample_bat is not None:
        print_experiment(
            "SAMPLE OUTPUT (from measured trial 1, batched)",
            sample_bat,
            prompts,
        )

    seq_stats = compute_mode_statistics("sequential", seq_records)
    bat_stats = compute_mode_statistics("batched", bat_records)
    print_benchmark_summary(seq_stats, bat_stats)


if __name__ == "__main__":
    main()