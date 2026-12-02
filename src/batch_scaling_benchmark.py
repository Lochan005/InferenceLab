"""
Batch-size scaling benchmark for SmolLM2-360M-Instruct (CPU, FP32).

Compares effective batch sizes 1, 2, and 4 over four fixed prompts with
fixed-length generation (64 new tokens per request, EOS early stop disabled).

Each measured trial produces 256 total output tokens (4 × 64).
Aggregate throughput = 256 / trial wall time.

Run from project root:

    python src/batch_scaling_benchmark.py
    python src/batch_scaling_benchmark.py --single
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Literal

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.generation.streamers import BaseStreamer

from metadata_capture import capture_metadata

# --- Configuration (aligned with concurrency_benchmark.py) -----------------

NUM_THREADS = 1
torch.set_num_threads(NUM_THREADS)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cpu"
DTYPE = torch.float32
MAX_NEW_TOKENS = 64
FIXED_OUTPUT_TOKENS = MAX_NEW_TOKENS
NUM_PROMPTS = 4
TOTAL_OUTPUT_TOKENS_PER_TRIAL = FIXED_OUTPUT_TOKENS * NUM_PROMPTS

BatchSize = Literal[1, 2, 4]
BATCH_SIZES: tuple[BatchSize, ...] = (1, 2, 4)

DEFAULT_PROMPT_A = "What is machine learning in one sentence?"
DEFAULT_PROMPT_B = "Why is the sky blue?"
DEFAULT_PROMPT_C = "Explain gravity in simple terms."
DEFAULT_PROMPT_D = "What is a neural network?"

WARMUP_ITERATIONS_PER_BATCH_SIZE = 2
MEASURED_TRIALS = 5

BENCHMARK_METADATA_PATH = Path("results/batch_scaling_metadata.json")

EXPERIMENT_CONFIG = {
    "experiment": "batch_size_scaling",
    "model": MODEL_ID,
    "precision": "FP32",
    "batch_sizes": [1, 2, 4],
    "max_new_tokens": MAX_NEW_TOKENS,
    "num_threads": NUM_THREADS,
    "warmup_iterations_per_batch_size": WARMUP_ITERATIONS_PER_BATCH_SIZE,
    "measured_trials": MEASURED_TRIALS,
}

# 2 warm-ups per batch size (6 total).
WARMUP_BATCH_SIZE_ORDER: tuple[BatchSize, ...] = (
    1,
    2,
    4,
    4,
    2,
    1,
)

# Each measured trial runs all three batch-size configs; order rotates per trial.
MEASURED_TRIAL_BATCH_ORDER: tuple[tuple[BatchSize, ...], ...] = (
    (1, 2, 4),
    (4, 1, 2),
    (2, 4, 1),
    (1, 4, 2),
    (4, 2, 1),
)


class TimingStreamer(BaseStreamer):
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


@dataclass
class GenerationCallMetrics:
    """One model.generate() invocation within a trial."""

    call_index: int
    effective_batch_size: int
    generation_time_s: float
    ttft_s: float | None
    tpot_s: float | None
    prompt_labels: list[str]
    ttft_label: str
    tpot_label: str


@dataclass
class RequestMetrics:
    prompt_label: str
    input_tokens: int
    output_tokens: int
    output_token_ids: list[int]
    completion_latency_s: float
    generation_call_index: int


@dataclass
class TrialRecord:
    trial_number: int
    batch_size: BatchSize
    wall_time_s: float
    total_output_tokens: int
    aggregate_throughput_tok_s: float
    request_metrics: list[RequestMetrics]
    generation_calls: list[GenerationCallMetrics]
    combined_process_rss_mb: float


@dataclass
class BatchSizeStatistics:
    batch_size: BatchSize
    wall_time_mean_s: float
    wall_time_median_s: float
    wall_time_pstdev_s: float
    throughput_mean_tok_s: float
    throughput_median_tok_s: float
    throughput_pstdev_s: float
    rss_mean_mb: float
    rss_median_mb: float
    rss_pstdev_mb: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-size scaling benchmark.")
    parser.add_argument("--prompt-a", type=str, default=DEFAULT_PROMPT_A)
    parser.add_argument("--prompt-b", type=str, default=DEFAULT_PROMPT_B)
    parser.add_argument("--prompt-c", type=str, default=DEFAULT_PROMPT_C)
    parser.add_argument("--prompt-d", type=str, default=DEFAULT_PROMPT_D)
    parser.add_argument(
        "--single",
        action="store_true",
        help="One trial per batch size without warm-up or statistics.",
    )
    return parser.parse_args()


def get_combined_process_rss_mb() -> float:
    rss_bytes = psutil.Process().memory_info().rss
    return rss_bytes / (1024 * 1024)


def load_tokenizer_and_model() -> tuple[AutoTokenizer, AutoModelForCausalLM, float]:
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model, time.perf_counter() - load_start


def make_fixed_length_generation_config() -> GenerationConfig:
    return GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        min_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        eos_token_id=[],
        use_cache=True,
    )


def tokenize_chat_prompt(tokenizer: AutoTokenizer, user_prompt: str) -> list[int]:
    token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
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
    batch = tokenizer.pad(
        {"input_ids": [tokenize_chat_prompt(tokenizer, user_prompt)]},
        padding=True,
        return_tensors="pt",
    )
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    return {
        "input_ids": batch["input_ids"].to(DEVICE),
        "attention_mask": batch["attention_mask"].to(DEVICE),
    }


def prepare_batched_inputs(
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> dict[str, torch.Tensor]:
    tokenizer.padding_side = "left"
    id_lists = [tokenize_chat_prompt(tokenizer, p) for p in prompts]
    batch = tokenizer.pad({"input_ids": id_lists}, padding=True, return_tensors="pt")
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["input_ids"].shape[0] == len(prompts)
    return {
        "input_ids": batch["input_ids"].to(DEVICE),
        "attention_mask": batch["attention_mask"].to(DEVICE),
    }


def compute_ttft_tpot(
    generation_time_s: float,
    gen_start: float,
    token_timestamps: list[float],
    output_token_count_for_tpot: int,
) -> tuple[float | None, float | None]:
    ttft_s = token_timestamps[0] - gen_start if token_timestamps else None
    tpot_s: float | None = None
    if output_token_count_for_tpot >= 2 and ttft_s is not None:
        tpot_s = (generation_time_s - ttft_s) / (output_token_count_for_tpot - 1)
    return ttft_s, tpot_s


def run_fixed_generate(
    model: AutoModelForCausalLM,
    inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, float, float, float | None, float | None, int]:
    """Returns output_ids, generation_time, gen_start, ttft, tpot, streamer_token_count."""
    batch_dim = inputs["input_ids"].shape[0]
    padded_width = inputs["input_ids"].shape[1]
    streamer = TimingStreamer()
    generation_config = make_fixed_length_generation_config()

    gen_start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            generation_config=generation_config,
            streamer=streamer,
        )
    generation_time_s = time.perf_counter() - gen_start

    assert output_ids.shape[0] == batch_dim
    streamer_steps = len(streamer.token_timestamps)
    if batch_dim == 1:
        assert_fixed_row_output(output_ids, 0, padded_width)
        tpot_count = FIXED_OUTPUT_TOKENS
    else:
        for row in range(batch_dim):
            assert_fixed_row_output(output_ids, row, padded_width)
        tpot_count = streamer_steps if streamer_steps > 0 else FIXED_OUTPUT_TOKENS

    ttft_s, tpot_s = compute_ttft_tpot(
        generation_time_s, gen_start, streamer.token_timestamps, tpot_count
    )
    return output_ids, generation_time_s, gen_start, ttft_s, tpot_s, streamer_steps


def assert_fixed_row_output(
    output_ids: torch.Tensor,
    row: int,
    padded_input_width: int,
) -> None:
    new_len = int(output_ids.shape[-1] - padded_input_width)
    assert new_len == FIXED_OUTPUT_TOKENS, (
        f"Row {row}: expected {FIXED_OUTPUT_TOKENS} new tokens, got {new_len}"
    )


def extract_row_token_ids(
    output_ids: torch.Tensor,
    row: int,
    padded_input_width: int,
) -> list[int]:
    return output_ids[row, padded_input_width:].tolist()


def ttft_metric_label(effective_batch_size: int) -> str:
    if effective_batch_size > 1:
        return "batch-level TTFT"
    return "request-level TTFT"


def tpot_metric_label(effective_batch_size: int) -> str:
    if effective_batch_size > 1:
        return "batch-level TPOT"
    return "request-level TPOT"


def run_trial_for_batch_size(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labeled_prompts: list[tuple[str, str]],
    batch_size: BatchSize,
) -> tuple[list[RequestMetrics], list[GenerationCallMetrics], float]:
    """
    Execute one trial for a batch-size configuration.

    Measurement boundary: tokenization/padding happens before wall_start.
    wall_start is immediately before the first generate(); wall_end after the last.
    """
    assert len(labeled_prompts) == NUM_PROMPTS
    labels = [label for label, _ in labeled_prompts]
    texts = [text for _, text in labeled_prompts]

    request_metrics: list[RequestMetrics] = []
    generation_calls: list[GenerationCallMetrics] = []
    call_index = 0

    if batch_size == 1:
        prepared = [
            (label, prepare_single_inputs(tokenizer, text))
            for label, text in labeled_prompts
        ]
        wall_start = time.perf_counter()
        for label, inputs in prepared:
            output_ids, gen_time, _, ttft, tpot, _ = run_fixed_generate(model, inputs)
            padded_w = inputs["input_ids"].shape[1]
            in_tok = int(inputs["attention_mask"][0].sum().item())
            completion = time.perf_counter() - wall_start
            generation_calls.append(
                GenerationCallMetrics(
                    call_index=call_index,
                    effective_batch_size=1,
                    generation_time_s=gen_time,
                    ttft_s=ttft,
                    tpot_s=tpot,
                    prompt_labels=[label],
                    ttft_label=ttft_metric_label(1),
                    tpot_label=tpot_metric_label(1),
                )
            )
            request_metrics.append(
                RequestMetrics(
                    prompt_label=label,
                    input_tokens=in_tok,
                    output_tokens=FIXED_OUTPUT_TOKENS,
                    output_token_ids=extract_row_token_ids(output_ids, 0, padded_w),
                    completion_latency_s=completion,
                    generation_call_index=call_index,
                )
            )
            call_index += 1
        wall_time_s = time.perf_counter() - wall_start

    else:
        chunks: list[tuple[list[str], list[str]]] = []
        for start in range(0, NUM_PROMPTS, batch_size):
            chunk_labels = labels[start : start + batch_size]
            chunk_texts = texts[start : start + batch_size]
            chunks.append((chunk_labels, chunk_texts))

        prepared_chunks = [
            (chunk_labels, prepare_batched_inputs(tokenizer, chunk_texts))
            for chunk_labels, chunk_texts in chunks
        ]

        wall_start = time.perf_counter()
        for chunk_labels, inputs in prepared_chunks:
            output_ids, gen_time, _, ttft, tpot, _ = run_fixed_generate(model, inputs)
            padded_w = inputs["input_ids"].shape[1]
            completion = time.perf_counter() - wall_start
            generation_calls.append(
                GenerationCallMetrics(
                    call_index=call_index,
                    effective_batch_size=batch_size,
                    generation_time_s=gen_time,
                    ttft_s=ttft,
                    tpot_s=tpot,
                    prompt_labels=chunk_labels,
                    ttft_label=ttft_metric_label(batch_size),
                    tpot_label=tpot_metric_label(batch_size),
                )
            )
            for row, label in enumerate(chunk_labels):
                request_metrics.append(
                    RequestMetrics(
                        prompt_label=label,
                        input_tokens=int(inputs["attention_mask"][row].sum().item()),
                        output_tokens=FIXED_OUTPUT_TOKENS,
                        output_token_ids=extract_row_token_ids(
                            output_ids, row, padded_w
                        ),
                        completion_latency_s=completion,
                        generation_call_index=call_index,
                    )
                )
            call_index += 1
        wall_time_s = time.perf_counter() - wall_start

    expected_calls = NUM_PROMPTS // batch_size
    assert len(generation_calls) == expected_calls
    assert len(request_metrics) == NUM_PROMPTS
    total_output = sum(r.output_tokens for r in request_metrics)
    assert total_output == TOTAL_OUTPUT_TOKENS_PER_TRIAL
    return request_metrics, generation_calls, wall_time_s


def build_trial_record(
    trial_number: int,
    batch_size: BatchSize,
    request_metrics: list[RequestMetrics],
    generation_calls: list[GenerationCallMetrics],
    wall_time_s: float,
) -> TrialRecord:
    throughput = TOTAL_OUTPUT_TOKENS_PER_TRIAL / wall_time_s if wall_time_s > 0 else 0.0
    return TrialRecord(
        trial_number=trial_number,
        batch_size=batch_size,
        wall_time_s=wall_time_s,
        total_output_tokens=TOTAL_OUTPUT_TOKENS_PER_TRIAL,
        aggregate_throughput_tok_s=throughput,
        request_metrics=request_metrics,
        generation_calls=generation_calls,
        combined_process_rss_mb=get_combined_process_rss_mb(),
    )


def run_warmup(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labeled_prompts: list[tuple[str, str]],
) -> None:
    for batch_size in WARMUP_BATCH_SIZE_ORDER:
        _ = run_trial_for_batch_size(model, tokenizer, labeled_prompts, batch_size)


def print_trial_record(record: TrialRecord) -> None:
    print(
        f"  Trial {record.trial_number} — batch size {record.batch_size}: "
        f"wall {record.wall_time_s:.3f} s | "
        f"{record.total_output_tokens} tok | "
        f"aggregate {record.aggregate_throughput_tok_s:.2f} tok/s | "
        f"combined RSS {record.combined_process_rss_mb:.1f} MB"
    )
    for call in record.generation_calls:
        ttft = f"{call.ttft_s:.3f} s" if call.ttft_s is not None else "N/A"
        tpot = f"{call.tpot_s:.3f} s" if call.tpot_s is not None else "N/A"
        print(
            f"    call {call.call_index} (bs={call.effective_batch_size}, "
            f"{', '.join(call.prompt_labels)}): "
            f"gen {call.generation_time_s:.3f} s | "
            f"{call.ttft_label} {ttft} | {call.tpot_label} {tpot}"
        )
    for req in record.request_metrics:
        print(
            f"    {req.prompt_label}: completion {req.completion_latency_s:.3f} s | "
            f"in {req.input_tokens} / out {req.output_tokens} tok "
            f"(call {req.generation_call_index})"
        )


def run_measured_benchmark(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labeled_prompts: list[tuple[str, str]],
) -> list[TrialRecord]:
    records: list[TrialRecord] = []
    assert len(MEASURED_TRIAL_BATCH_ORDER) == MEASURED_TRIALS
    for trial_number, batch_order in enumerate(MEASURED_TRIAL_BATCH_ORDER, start=1):
        for batch_size in batch_order:
            reqs, calls, wall = run_trial_for_batch_size(
                model, tokenizer, labeled_prompts, batch_size
            )
            record = build_trial_record(trial_number, batch_size, reqs, calls, wall)
            records.append(record)
            print_trial_record(record)
    return records


def population_std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) >= 2 else 0.0


def compute_batch_statistics(
    batch_size: BatchSize,
    records: list[TrialRecord],
) -> BatchSizeStatistics:
    subset = [r for r in records if r.batch_size == batch_size]
    walls = [r.wall_time_s for r in subset]
    throughputs = [r.aggregate_throughput_tok_s for r in subset]
    rss = [r.combined_process_rss_mb for r in subset]
    return BatchSizeStatistics(
        batch_size=batch_size,
        wall_time_mean_s=statistics.mean(walls),
        wall_time_median_s=statistics.median(walls),
        wall_time_pstdev_s=population_std(walls),
        throughput_mean_tok_s=statistics.mean(throughputs),
        throughput_median_tok_s=statistics.median(throughputs),
        throughput_pstdev_s=population_std(throughputs),
        rss_mean_mb=statistics.mean(rss),
        rss_median_mb=statistics.median(rss),
        rss_pstdev_mb=population_std(rss),
    )


def print_batch_statistics(stats: BatchSizeStatistics, n: int) -> None:
    print(f"\n  BATCH SIZE {stats.batch_size} ({n} trials)")
    print(
        f"    Wall time — mean: {stats.wall_time_mean_s:.3f} s | "
        f"median: {stats.wall_time_median_s:.3f} s | "
        f"population std dev: {stats.wall_time_pstdev_s:.3f} s"
    )
    print(
        f"    Throughput (256/wall) — mean: {stats.throughput_mean_tok_s:.2f} tok/s | "
        f"median: {stats.throughput_median_tok_s:.2f} tok/s | "
        f"population std dev: {stats.throughput_pstdev_s:.2f} tok/s"
    )
    print(
        f"    Combined process RSS — mean: {stats.rss_mean_mb:.1f} MB | "
        f"median: {stats.rss_median_mb:.1f} MB | "
        f"population std dev: {stats.rss_pstdev_mb:.1f} MB"
    )


def print_summary(load_time_s: float, records: list[TrialRecord]) -> None:
    separator = "=" * 60
    print(f"\n{separator}")
    print("BENCHMARK SUMMARY")
    print(separator)
    print(f"  Model load time: {load_time_s:.3f} s (excluded from generation)")
    print(f"  NUM_THREADS: {NUM_THREADS} | tokens per trial: {TOTAL_OUTPUT_TOKENS_PER_TRIAL}")

    stats_map = {
        bs: compute_batch_statistics(bs, records) for bs in BATCH_SIZES
    }
    for bs in BATCH_SIZES:
        n = sum(1 for r in records if r.batch_size == bs)
        print_batch_statistics(stats_map[bs], n)

    base = stats_map[1].throughput_mean_tok_s
    if base > 0:
        print("\n  Mean throughput vs batch size 1:")
        for bs in (2, 4):
            print(
                f"    batch {bs} / batch 1: "
                f"{stats_map[bs].throughput_mean_tok_s / base:.3f}x"
            )
    print(separator)


def save_benchmark_metadata() -> Path:
    """Persist system + experiment metadata (requires torch thread config already set)."""
    metadata = capture_metadata(EXPERIMENT_CONFIG)
    BENCHMARK_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BENCHMARK_METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    resolved = BENCHMARK_METADATA_PATH.resolve()
    print(f"\nBenchmark metadata saved to {resolved}")
    return resolved


def main() -> None:
    args = parse_args()
    labeled_prompts = [
        ("prompt_a", args.prompt_a.strip()),
        ("prompt_b", args.prompt_b.strip()),
        ("prompt_c", args.prompt_c.strip()),
        ("prompt_d", args.prompt_d.strip()),
    ]
    if not all(text for _, text in labeled_prompts):
        print("All four prompts must be non-empty.")
        return

    print(f"Model: {MODEL_ID} | CPU FP32 | batch sizes {BATCH_SIZES}")
    print(
        f"Fixed {FIXED_OUTPUT_TOKENS} new tokens per request | "
        f"{TOTAL_OUTPUT_TOKENS_PER_TRIAL} tokens per trial"
    )

    tokenizer, model, load_time_s = load_tokenizer_and_model()
    print(f"Model load time: {load_time_s:.3f} s")

    if args.single:
        for bs in BATCH_SIZES:
            reqs, calls, wall = run_trial_for_batch_size(
                model, tokenizer, labeled_prompts, bs
            )
            print_trial_record(
                build_trial_record(1, bs, reqs, calls, wall)
            )
        save_benchmark_metadata()
        return

    print(
        f"\nWarm-up ({WARMUP_ITERATIONS_PER_BATCH_SIZE} per batch size, discarded)..."
    )
    run_warmup(model, tokenizer, labeled_prompts)
    print("Warm-up complete.")

    print("\nMeasured trials (rotating batch-size order):")
    records = run_measured_benchmark(model, tokenizer, labeled_prompts)
    print_summary(load_time_s, records)
    save_benchmark_metadata()


if __name__ == "__main__":
    main()