"""
Concurrency benchmark: sequential vs threaded concurrent vs static batch-2.

Compares two prompts under identical fixed-length generation (64 new tokens, no EOS
early stop) on CPU FP32 SmolLM2-360M-Instruct.

Concurrent mode uses ThreadPoolExecutor with a global lock around model.generate()
because a single shared PreTrainedModel is not safe for unsynchronized parallel calls.

Run from project root:

    python src/concurrency_benchmark.py
    python src/concurrency_benchmark.py --single
"""

from __future__ import annotations

import argparse
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.generation.streamers import BaseStreamer

# --- Configuration (aligned with batch_inference / quantization_benchmark) ---

NUM_THREADS = 1
torch.set_num_threads(NUM_THREADS)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cpu"
DTYPE = torch.float32
MAX_NEW_TOKENS = 64
FIXED_OUTPUT_TOKENS = MAX_NEW_TOKENS
NUM_PROMPTS = 2
BATCH_SIZE = 2

DEFAULT_PROMPT_A = "What is machine learning in one sentence?"
DEFAULT_PROMPT_B = "Why is the sky blue?"

WARMUP_ITERATIONS_PER_MODE = 2
MEASURED_TRIALS = 5

InferenceMode = Literal["sequential", "concurrent", "batched"]

# 2 warm-ups per mode (6 total), rotated.
WARMUP_MODE_ORDER: tuple[InferenceMode, ...] = (
    "sequential",
    "concurrent",
    "batched",
    "batched",
    "concurrent",
    "sequential",
)

# Five measured trials; each trial runs all three modes (order rotates).
MEASURED_TRIAL_MODE_ORDER: tuple[tuple[InferenceMode, ...], ...] = (
    ("sequential", "concurrent", "batched"),
    ("batched", "sequential", "concurrent"),
    ("concurrent", "batched", "sequential"),
    ("sequential", "batched", "concurrent"),
    ("batched", "concurrent", "sequential"),
)

# Global lock: only model.generate() runs inside the critical section.
GENERATION_LOCK = threading.Lock()


class TimingStreamer(BaseStreamer):
    """Skip first put() (prompt); timestamp each generated token (Transformers 5.x)."""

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
class RequestMetrics:
    """Metrics for one prompt within a trial arm."""

    prompt_label: str
    input_tokens: int
    output_tokens: int
    output_token_ids: list[int]
    generation_time_s: float
    ttft_s: float | None
    tpot_s: float | None
    per_prompt_tokens_per_second: float
    queue_latency_s: float | None
    completion_latency_s: float | None


@dataclass
class TrialArmRecord:
    """One mode execution within a measured trial (both prompts)."""

    trial_number: int
    mode: InferenceMode
    wall_time_s: float
    total_output_tokens: int
    aggregate_throughput_tok_s: float
    request_metrics: list[RequestMetrics]
    batch_ttft_s: float | None
    batch_tpot_s: float | None
    combined_process_rss_mb: float


@dataclass
class ModeStatistics:
    mode: InferenceMode
    wall_time_mean_s: float
    wall_time_median_s: float
    wall_time_pstdev_s: float
    throughput_mean_tok_s: float
    throughput_median_tok_s: float
    throughput_pstdev_tok_s: float
    rss_median_mb: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare sequential, concurrent, and batched inference.",
    )
    parser.add_argument("--prompt-a", type=str, default=DEFAULT_PROMPT_A)
    parser.add_argument("--prompt-b", type=str, default=DEFAULT_PROMPT_B)
    parser.add_argument(
        "--single",
        action="store_true",
        help="One trial arm per mode without warm-up or statistics.",
    )
    return parser.parse_args()


def get_combined_process_rss_mb() -> float:
    rss_bytes = psutil.Process().memory_info().rss
    return rss_bytes / (1024 * 1024)


def load_tokenizer_and_model() -> tuple[AutoTokenizer, AutoModelForCausalLM, float]:
    """Load once; load time is not part of generation measurements."""
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE)
    model.to(DEVICE)
    model.eval()
    load_time_s = time.perf_counter() - load_start
    return tokenizer, model, load_time_s


def make_fixed_length_generation_config() -> GenerationConfig:
    """Exactly 64 new tokens; disable EOS early stopping (Transformers 5.x)."""
    return GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        min_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        eos_token_id=[],
        use_cache=True,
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


def prepare_single_inputs(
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


def prepare_batched_inputs(
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> dict[str, torch.Tensor]:
    assert len(prompts) == BATCH_SIZE
    tokenizer.padding_side = "left"
    id_lists = [tokenize_chat_prompt(tokenizer, p) for p in prompts]
    batch = tokenizer.pad({"input_ids": id_lists}, padding=True, return_tensors="pt")
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["input_ids"].shape[0] == BATCH_SIZE
    return {
        "input_ids": batch["input_ids"].to(DEVICE),
        "attention_mask": batch["attention_mask"].to(DEVICE),
    }


def compute_ttft_tpot(
    generation_time_s: float,
    gen_start: float,
    token_timestamps: list[float],
    output_tokens: int,
) -> tuple[float | None, float | None]:
    ttft_s = token_timestamps[0] - gen_start if token_timestamps else None
    tpot_s: float | None = None
    if output_tokens >= 2 and ttft_s is not None:
        tpot_s = (generation_time_s - ttft_s) / (output_tokens - 1)
    return ttft_s, tpot_s


def assert_fixed_output_length(output_ids: torch.Tensor, input_length: int) -> int:
    output_tokens = int(output_ids.shape[-1] - input_length)
    assert output_tokens == FIXED_OUTPUT_TOKENS, (
        f"Expected {FIXED_OUTPUT_TOKENS} new tokens, got {output_tokens}"
    )
    return output_tokens


def extract_output_token_ids(output_ids: torch.Tensor, input_length: int) -> list[int]:
    return output_ids[0, input_length:].tolist()


def decode_response(
    tokenizer: AutoTokenizer,
    output_ids: torch.Tensor,
    input_length: int,
) -> str:
    return tokenizer.decode(output_ids[0, input_length:], skip_special_tokens=True)


def generate_single_locked(
    model: AutoModelForCausalLM,
    inputs: dict[str, torch.Tensor],
    *,
    submit_time: float | None,
) -> dict[str, Any]:
    """
    Run one fixed-length generation inside GENERATION_LOCK.

    Returns timing breakdown and outputs. gen_start is immediately before generate().
    Queue latency is time from submit_time until the lock is acquired (concurrent only).
    """
    input_length = inputs["input_ids"].shape[-1]
    streamer = TimingStreamer()
    generation_config = make_fixed_length_generation_config()

    queue_latency_s: float | None = None
    with GENERATION_LOCK:
        if submit_time is not None:
            queue_latency_s = time.perf_counter() - submit_time
        gen_start = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                generation_config=generation_config,
                streamer=streamer,
            )
        generation_time_s = time.perf_counter() - gen_start

    output_tokens = assert_fixed_output_length(output_ids, input_length)
    assert len(streamer.token_timestamps) == output_tokens
    completion_time = time.perf_counter()
    completion_latency_s = (
        completion_time - submit_time if submit_time is not None else None
    )

    ttft_s, tpot_s = compute_ttft_tpot(
        generation_time_s, gen_start, streamer.token_timestamps, output_tokens
    )

    return {
        "output_ids": output_ids,
        "input_length": input_length,
        "generation_time_s": generation_time_s,
        "queue_latency_s": queue_latency_s,
        "completion_latency_s": completion_latency_s,
        "ttft_s": ttft_s,
        "tpot_s": tpot_s,
        "output_token_ids": extract_output_token_ids(output_ids, input_length),
    }


def build_request_metrics(
    tokenizer: AutoTokenizer,
    prompt_label: str,
    result: dict[str, Any],
) -> RequestMetrics:
    gen_t = result["generation_time_s"]
    out_tok = len(result["output_token_ids"])
    return RequestMetrics(
        prompt_label=prompt_label,
        input_tokens=result["input_length"],
        output_tokens=out_tok,
        output_token_ids=result["output_token_ids"],
        generation_time_s=gen_t,
        ttft_s=result["ttft_s"],
        tpot_s=result["tpot_s"],
        per_prompt_tokens_per_second=out_tok / gen_t if gen_t > 0 else 0.0,
        queue_latency_s=result["queue_latency_s"],
        completion_latency_s=result["completion_latency_s"],
    )


def run_sequential_arm(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labeled_prompts: list[tuple[str, str]],
) -> tuple[list[RequestMetrics], float]:
    """Wall clock spans both generate() calls only (input prep is outside the timer)."""
    prepared: list[tuple[str, dict[str, torch.Tensor]]] = [
        (label, prepare_single_inputs(tokenizer, text))
        for label, text in labeled_prompts
    ]

    wall_start = time.perf_counter()
    metrics: list[RequestMetrics] = []
    for label, inputs in prepared:
        result = generate_single_locked(model, inputs, submit_time=None)
        metrics.append(build_request_metrics(tokenizer, label, result))
    wall_time_s = time.perf_counter() - wall_start
    return metrics, wall_time_s


@dataclass(frozen=True)
class ConcurrentTask:
    prompt_label: str
    inputs: dict[str, torch.Tensor]


def _concurrent_worker(
    model: AutoModelForCausalLM,
    inputs: dict[str, torch.Tensor],
    submit_time: float,
) -> dict[str, Any]:
    return generate_single_locked(model, inputs, submit_time=submit_time)


def run_concurrent_arm(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labeled_prompts: list[tuple[str, str]],
) -> tuple[list[RequestMetrics], float]:
    """
    Submit two tasks to ThreadPoolExecutor; each measures queue / generation / completion.

    submit_time is recorded immediately before executor.submit() (task queued).
    Queue latency: submit_time → lock acquired.
    Generation time: inside model.generate() only (under lock).
    Completion latency: submit_time → worker returns after generate finishes.
    Trial wall clock: first submit until both futures finish (excludes pool create/shutdown).
    """
    tasks: list[ConcurrentTask] = [
        ConcurrentTask(
            prompt_label=label,
            inputs=prepare_single_inputs(tokenizer, text),
        )
        for label, text in labeled_prompts
    ]

    executor = ThreadPoolExecutor(max_workers=2)
    futures_with_labels: list[tuple[str, Any]] = []
    try:
        wall_start = time.perf_counter()
        for task in tasks:
            submit_time = time.perf_counter()
            future = executor.submit(
                _concurrent_worker, model, task.inputs, submit_time
            )
            futures_with_labels.append((task.prompt_label, future))
        results = [future.result() for _, future in futures_with_labels]
        wall_time_s = time.perf_counter() - wall_start
    finally:
        executor.shutdown(wait=True)

    metrics = [
        build_request_metrics(tokenizer, futures_with_labels[i][0], results[i])
        for i in range(len(results))
    ]
    return metrics, wall_time_s


def run_batched_arm(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labeled_prompts: list[tuple[str, str]],
) -> tuple[list[RequestMetrics], float, float | None, float | None]:
    """Single batched generate(); per-request latency equals full batch wall time."""
    texts = [text for _, text in labeled_prompts]
    labels = [label for label, _ in labeled_prompts]
    inputs = prepare_batched_inputs(tokenizer, texts)
    padded_input_width = inputs["input_ids"].shape[1]
    input_token_counts = [
        int(inputs["attention_mask"][i].sum().item()) for i in range(BATCH_SIZE)
    ]

    streamer = TimingStreamer()
    generation_config = make_fixed_length_generation_config()

    wall_start = time.perf_counter()
    with GENERATION_LOCK:
        gen_start = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                generation_config=generation_config,
                streamer=streamer,
            )
        generation_time_s = time.perf_counter() - gen_start
    wall_time_s = time.perf_counter() - wall_start

    assert output_ids.shape[0] == BATCH_SIZE
    metrics: list[RequestMetrics] = []
    total_new_tokens = 0
    for i, label in enumerate(labels):
        new_ids = output_ids[i, padded_input_width:]
        output_tokens = int(new_ids.shape[0])
        assert output_tokens == FIXED_OUTPUT_TOKENS, (
            f"Batch row {i}: expected {FIXED_OUTPUT_TOKENS} tokens, got {output_tokens}"
        )
        total_new_tokens += output_tokens
        token_ids = new_ids.tolist()
        ttft_s: float | None = None
        tpot_s: float | None = None
        if i == 0:
            ttft_s, tpot_s = compute_ttft_tpot(
                generation_time_s,
                gen_start,
                streamer.token_timestamps,
                len(streamer.token_timestamps),
            )
        metrics.append(
            RequestMetrics(
                prompt_label=label,
                input_tokens=input_token_counts[i],
                output_tokens=output_tokens,
                output_token_ids=token_ids,
                generation_time_s=wall_time_s,
                ttft_s=ttft_s,
                tpot_s=tpot_s,
                per_prompt_tokens_per_second=(
                    output_tokens / wall_time_s if wall_time_s > 0 else 0.0
                ),
                queue_latency_s=None,
                completion_latency_s=wall_time_s,
            )
        )

    assert total_new_tokens == FIXED_OUTPUT_TOKENS * NUM_PROMPTS
    batch_ttft_s, batch_tpot_s = compute_ttft_tpot(
        generation_time_s,
        gen_start,
        streamer.token_timestamps,
        len(streamer.token_timestamps),
    )
    return metrics, wall_time_s, batch_ttft_s, batch_tpot_s


def trial_aggregate_throughput(total_output_tokens: int, wall_time_s: float) -> float:
    return total_output_tokens / wall_time_s if wall_time_s > 0 else 0.0


def run_mode_arm(
    mode: InferenceMode,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labeled_prompts: list[tuple[str, str]],
) -> tuple[list[RequestMetrics], float, float | None, float | None]:
    if mode == "sequential":
        metrics, wall = run_sequential_arm(model, tokenizer, labeled_prompts)
        return metrics, wall, None, None
    if mode == "concurrent":
        metrics, wall = run_concurrent_arm(model, tokenizer, labeled_prompts)
        return metrics, wall, None, None
    metrics, wall, batch_ttft, batch_tpot = run_batched_arm(
        model, tokenizer, labeled_prompts
    )
    return metrics, wall, batch_ttft, batch_tpot


def run_warmup(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labeled_prompts: list[tuple[str, str]],
) -> None:
    for mode in WARMUP_MODE_ORDER:
        _ = run_mode_arm(mode, model, tokenizer, labeled_prompts)


def build_trial_record(
    trial_number: int,
    mode: InferenceMode,
    request_metrics: list[RequestMetrics],
    wall_time_s: float,
    batch_ttft_s: float | None,
    batch_tpot_s: float | None,
) -> TrialArmRecord:
    total_output_tokens = sum(m.output_tokens for m in request_metrics)
    return TrialArmRecord(
        trial_number=trial_number,
        mode=mode,
        wall_time_s=wall_time_s,
        total_output_tokens=total_output_tokens,
        aggregate_throughput_tok_s=trial_aggregate_throughput(
            total_output_tokens, wall_time_s
        ),
        request_metrics=request_metrics,
        batch_ttft_s=batch_ttft_s,
        batch_tpot_s=batch_tpot_s,
        combined_process_rss_mb=get_combined_process_rss_mb(),
    )


def print_request_line(mode: InferenceMode, trial: int, req: RequestMetrics) -> None:
    ttft = f"{req.ttft_s:.3f} s" if req.ttft_s is not None else "N/A"
    tpot = f"{req.tpot_s:.3f} s" if req.tpot_s is not None else "N/A"
    line = (
        f"    {req.prompt_label}: gen {req.generation_time_s:.3f} s | "
        f"{req.output_tokens} tok | {req.per_prompt_tokens_per_second:.2f} tok/s | "
        f"TTFT {ttft} | TPOT {tpot}"
    )
    if mode == "concurrent" and req.queue_latency_s is not None:
        line += (
            f" | queue {req.queue_latency_s:.3f} s | "
            f"completion {req.completion_latency_s:.3f} s"
        )
    if mode == "batched":
        line += " | batch completion latency"
    print(line)


def print_trial_arm(record: TrialArmRecord) -> None:
    print(
        f"  Trial {record.trial_number} — {record.mode}: "
        f"wall {record.wall_time_s:.3f} s | "
        f"{record.total_output_tokens} tok | "
        f"aggregate {record.aggregate_throughput_tok_s:.2f} tok/s | "
        f"combined RSS {record.combined_process_rss_mb:.1f} MB"
    )
    for req in record.request_metrics:
        print_request_line(record.mode, record.trial_number, req)
    if record.mode == "batched" and record.batch_ttft_s is not None:
        print(
            f"    batch TTFT {record.batch_ttft_s:.3f} s | "
            f"batch TPOT {record.batch_tpot_s:.3f} s"
        )


def run_measured_benchmark(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    labeled_prompts: list[tuple[str, str]],
) -> list[TrialArmRecord]:
    records: list[TrialArmRecord] = []
    assert len(MEASURED_TRIAL_MODE_ORDER) == MEASURED_TRIALS

    for trial_number, mode_order in enumerate(MEASURED_TRIAL_MODE_ORDER, start=1):
        for mode in mode_order:
            metrics, wall, batch_ttft, batch_tpot = run_mode_arm(
                mode, model, tokenizer, labeled_prompts
            )
            record = build_trial_record(
                trial_number, mode, metrics, wall, batch_ttft, batch_tpot
            )
            records.append(record)
            print_trial_arm(record)
    return records


def population_std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) >= 2 else 0.0


def compute_mode_statistics(
    mode: InferenceMode,
    records: list[TrialArmRecord],
) -> ModeStatistics:
    mode_records = [r for r in records if r.mode == mode]
    walls = [r.wall_time_s for r in mode_records]
    throughputs = [r.aggregate_throughput_tok_s for r in mode_records]
    rss_values = [r.combined_process_rss_mb for r in mode_records]
    return ModeStatistics(
        mode=mode,
        wall_time_mean_s=statistics.mean(walls),
        wall_time_median_s=statistics.median(walls),
        wall_time_pstdev_s=population_std(walls),
        throughput_mean_tok_s=statistics.mean(throughputs),
        throughput_median_tok_s=statistics.median(throughputs),
        throughput_pstdev_tok_s=population_std(throughputs),
        rss_median_mb=statistics.median(rss_values),
    )


def print_mode_statistics(stats: ModeStatistics, n_trials: int) -> None:
    print(f"\n  {stats.mode.upper()} ({n_trials} trial arms)")
    print(
        f"    Wall time — mean: {stats.wall_time_mean_s:.3f} s | "
        f"median: {stats.wall_time_median_s:.3f} s | "
        f"population std dev: {stats.wall_time_pstdev_s:.3f} s"
    )
    print(
        f"    Trial aggregate throughput — mean: {stats.throughput_mean_tok_s:.2f} tok/s | "
        f"median: {stats.throughput_median_tok_s:.2f} tok/s | "
        f"population std dev: {stats.throughput_pstdev_tok_s:.2f} tok/s"
    )
    print(
        f"    Combined process RSS — median across trials: {stats.rss_median_mb:.1f} MB "
        f"(not per-model memory)"
    )


def print_benchmark_summary(
    load_time_s: float,
    records: list[TrialArmRecord],
) -> None:
    separator = "=" * 60
    print(f"\n{separator}")
    print("BENCHMARK SUMMARY")
    print(separator)
    print(f"  Model load time: {load_time_s:.3f} s (excluded from generation stats)")
    print(f"  NUM_THREADS: {NUM_THREADS} | fixed new tokens: {FIXED_OUTPUT_TOKENS}")

    modes: tuple[InferenceMode, ...] = ("sequential", "concurrent", "batched")
    stats_map = {
        mode: compute_mode_statistics(mode, records)
        for mode in modes
    }
    for mode in modes:
        n = sum(1 for r in records if r.mode == mode)
        print_mode_statistics(stats_map[mode], n)

    seq = stats_map["sequential"]
    conc = stats_map["concurrent"]
    bat = stats_map["batched"]
    if seq.throughput_mean_tok_s > 0:
        print(
            f"\n  Mean trial aggregate throughput ratios:"
        )
        print(
            f"    concurrent / sequential: "
            f"{conc.throughput_mean_tok_s / seq.throughput_mean_tok_s:.3f}x"
        )
        print(
            f"    batched / sequential: "
            f"{bat.throughput_mean_tok_s / seq.throughput_mean_tok_s:.3f}x"
        )
    print(separator)


def main() -> None:
    args = parse_args()
    labeled_prompts = [
        ("prompt_a", args.prompt_a.strip()),
        ("prompt_b", args.prompt_b.strip()),
    ]
    if not all(text for _, text in labeled_prompts):
        print("Both prompts must be non-empty.")
        return

    print(f"Model: {MODEL_ID} | device: {DEVICE} | FP32")
    print(
        f"Fixed new tokens: {FIXED_OUTPUT_TOKENS} (EOS early stop disabled) | "
        f"NUM_THREADS: {NUM_THREADS}"
    )

    tokenizer, model, load_time_s = load_tokenizer_and_model()
    print(f"Model load time: {load_time_s:.3f} s")

    if args.single:
        for mode in ("sequential", "concurrent", "batched"):
            metrics, wall, batch_ttft, batch_tpot = run_mode_arm(
                mode, model, tokenizer, labeled_prompts
            )
            record = build_trial_record(1, mode, metrics, wall, batch_ttft, batch_tpot)
            print_trial_arm(record)
        return

    print(
        f"\nWarm-up ({WARMUP_ITERATIONS_PER_MODE} per mode, discarded)..."
    )
    run_warmup(model, tokenizer, labeled_prompts)
    print("Warm-up complete.")

    print("\nMeasured trials (alternating mode order within each trial):")
    records = run_measured_benchmark(model, tokenizer, labeled_prompts)
    print_benchmark_summary(load_time_s, records)


if __name__ == "__main__":
    main()