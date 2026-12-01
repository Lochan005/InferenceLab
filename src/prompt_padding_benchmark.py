"""
Prompt-length and left-padding overhead benchmark (SmolLM2-360M-Instruct, CPU FP32).

Four prompts with ~32 / 64 / 128 / 256 chat-template input tokens (actual counts
reported). Compares batch-size 1, length-matched pairs, mixed-length pairs, and
batch of four. Fixed 64 new tokens per request (EOS disabled); 256 tokens/trial.

Run from project root:

    python src/prompt_padding_benchmark.py
    python src/prompt_padding_benchmark.py --single
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from typing import Literal

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.generation.streamers import BaseStreamer

# --- Configuration (patterns from batch_scaling_benchmark.py) ---------------

NUM_THREADS = 1
torch.set_num_threads(NUM_THREADS)

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cpu"
DTYPE = torch.float32
MAX_NEW_TOKENS = 64
FIXED_OUTPUT_TOKENS = MAX_NEW_TOKENS
NUM_PROMPTS = 4
TOTAL_OUTPUT_TOKENS_PER_TRIAL = FIXED_OUTPUT_TOKENS * NUM_PROMPTS

ConfigurationId = Literal["bs1", "bs2_matched", "bs2_mixed", "bs4"]
CONFIGURATION_IDS: tuple[ConfigurationId, ...] = (
    "bs1",
    "bs2_matched",
    "bs2_mixed",
    "bs4",
)

CONFIG_DISPLAY: dict[ConfigurationId, str] = {
    "bs1": "batch size 1 (4× single)",
    "bs2_matched": "batch size 2, length-matched (A+B, C+D)",
    "bs2_mixed": "batch size 2, mixed-length (A+D, B+C)",
    "bs4": "batch size 4 (A+B+C+D)",
}

# Prompt targets (after chat template); actual counts are measured at runtime.
TARGET_INPUT_TOKENS: dict[str, int] = {
    "prompt_a": 32,
    "prompt_b": 64,
    "prompt_c": 128,
    "prompt_d": 256,
}

QUESTION_BY_LABEL: dict[str, str] = {
    # Shortest practical question: chat template overhead leaves ~32 tokens here.
    "prompt_a": "ML?",
    "prompt_b": "Why is the sky blue?",
    "prompt_c": "Explain gravity in simple terms.",
    "prompt_d": "What is a neural network?",
}

FILLER_UNIT = (
    "Synthetic context for padding benchmark. "
    "Deterministic filler text repeats verbatim. "
)

CONFIG_CHUNK_LABELS: dict[ConfigurationId, tuple[tuple[str, ...], ...]] = {
    "bs1": (
        ("prompt_a",),
        ("prompt_b",),
        ("prompt_c",),
        ("prompt_d",),
    ),
    "bs2_matched": (
        ("prompt_a", "prompt_b"),
        ("prompt_c", "prompt_d"),
    ),
    "bs2_mixed": (
        ("prompt_a", "prompt_d"),
        ("prompt_b", "prompt_c"),
    ),
    "bs4": (("prompt_a", "prompt_b", "prompt_c", "prompt_d"),),
}

WARMUP_ITERATIONS_PER_CONFIG = 2
MEASURED_TRIALS = 5

WARMUP_CONFIG_ORDER: tuple[ConfigurationId, ...] = (
    "bs1",
    "bs2_matched",
    "bs2_mixed",
    "bs4",
    "bs4",
    "bs2_mixed",
    "bs2_matched",
    "bs1",
)

MEASURED_TRIAL_CONFIG_ORDER: tuple[tuple[ConfigurationId, ...], ...] = (
    ("bs1", "bs2_matched", "bs2_mixed", "bs4"),
    ("bs4", "bs1", "bs2_matched", "bs2_mixed"),
    ("bs2_mixed", "bs4", "bs1", "bs2_matched"),
    ("bs1", "bs4", "bs2_mixed", "bs2_matched"),
    ("bs2_matched", "bs2_mixed", "bs4", "bs1"),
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
class LabeledPrompt:
    label: str
    text: str
    input_tokens: int


@dataclass
class PaddingCallStats:
    padded_sequence_width: int
    padding_positions: int
    total_tensor_positions: int
    padding_fraction: float
    per_row_input_tokens: list[int]
    per_row_padding_positions: list[int]


@dataclass
class GenerationCallMetrics:
    call_index: int
    effective_batch_size: int
    generation_time_s: float
    ttft_s: float | None
    tpot_s: float | None
    prompt_labels: list[str]
    ttft_label: str
    tpot_label: str
    padding: PaddingCallStats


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
    configuration: ConfigurationId
    wall_time_s: float
    total_output_tokens: int
    aggregate_throughput_tok_s: float
    total_padding_positions: int
    total_tensor_input_positions: int
    trial_padding_fraction: float
    request_metrics: list[RequestMetrics]
    generation_calls: list[GenerationCallMetrics]
    combined_process_rss_mb: float


@dataclass
class ConfigStatistics:
    configuration: ConfigurationId
    wall_time_mean_s: float
    wall_time_median_s: float
    wall_time_pstdev_s: float
    throughput_mean_tok_s: float
    throughput_median_tok_s: float
    throughput_pstdev_s: float
    padding_fraction_mean: float
    padding_fraction_median: float
    padding_fraction_pstdev: float
    rss_mean_mb: float
    rss_median_mb: float
    rss_pstdev_mb: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prompt length and left-padding overhead benchmark."
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="One trial per configuration without warm-up or statistics.",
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


def count_chat_template_tokens(tokenizer: AutoTokenizer, user_content: str) -> int:
    return len(tokenize_chat_prompt(tokenizer, user_content))


def build_user_content_with_target_tokens(
    tokenizer: AutoTokenizer,
    question: str,
    target_tokens: int,
) -> tuple[str, int]:
    """Prefix deterministic filler; question stays at the end of the user message."""
    base_count = count_chat_template_tokens(tokenizer, question)
    if base_count > target_tokens:
        # Cannot shrink below the question + template; report actual count.
        return question, base_count
    if base_count == target_tokens:
        return question, base_count

    low, high = 0, 1
    while (
        count_chat_template_tokens(tokenizer, FILLER_UNIT * high + question)
        < target_tokens
    ):
        high *= 2
        if high > 1_000_000:
            raise RuntimeError("Filler expansion exceeded limit")

    best_text = question
    best_count = base_count
    best_delta = abs(base_count - target_tokens)

    while low <= high:
        mid = (low + high) // 2
        text = FILLER_UNIT * mid + question
        count = count_chat_template_tokens(tokenizer, text)
        delta = abs(count - target_tokens)
        if delta < best_delta or (delta == best_delta and count <= target_tokens):
            best_delta = delta
            best_units = mid
            best_text = text
            best_count = count
        if count < target_tokens:
            low = mid + 1
        else:
            high = mid - 1

    return best_text, best_count


def build_labeled_prompts(tokenizer: AutoTokenizer) -> list[LabeledPrompt]:
    prompts: list[LabeledPrompt] = []
    for label in ("prompt_a", "prompt_b", "prompt_c", "prompt_d"):
        target = TARGET_INPUT_TOKENS[label]
        question = QUESTION_BY_LABEL[label]
        text, actual = build_user_content_with_target_tokens(
            tokenizer, question, target
        )
        prompts.append(LabeledPrompt(label=label, text=text, input_tokens=actual))
    return prompts


def prompt_text_map(prompts: list[LabeledPrompt]) -> dict[str, str]:
    return {p.label: p.text for p in prompts}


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


def compute_padding_stats(inputs: dict[str, torch.Tensor]) -> PaddingCallStats:
    width = int(inputs["input_ids"].shape[1])
    batch = int(inputs["input_ids"].shape[0])
    per_row_input: list[int] = []
    per_row_pad: list[int] = []
    padding_positions = 0
    for row in range(batch):
        in_tok = int(inputs["attention_mask"][row].sum().item())
        pad = width - in_tok
        per_row_input.append(in_tok)
        per_row_pad.append(pad)
        padding_positions += pad
    total_tensor_positions = batch * width
    frac = (
        padding_positions / total_tensor_positions if total_tensor_positions else 0.0
    )
    return PaddingCallStats(
        padded_sequence_width=width,
        padding_positions=padding_positions,
        total_tensor_positions=total_tensor_positions,
        padding_fraction=frac,
        per_row_input_tokens=per_row_input,
        per_row_padding_positions=per_row_pad,
    )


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


def run_fixed_generate(
    model: AutoModelForCausalLM,
    inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, float, float | None, float | None, int]:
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
    return output_ids, generation_time_s, ttft_s, tpot_s, streamer_steps


def expected_generation_calls(configuration: ConfigurationId) -> int:
    return len(CONFIG_CHUNK_LABELS[configuration])


def run_trial_for_configuration(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    texts_by_label: dict[str, str],
    configuration: ConfigurationId,
) -> tuple[list[RequestMetrics], list[GenerationCallMetrics], float]:
    """
    Measurement boundary: tokenization/padding happens before wall_start.
    wall_start is immediately before the first generate(); wall_end after the last.
    """
    chunks = CONFIG_CHUNK_LABELS[configuration]
    prepared_chunks: list[tuple[tuple[str, ...], dict[str, torch.Tensor], PaddingCallStats]] = []
    for chunk_labels in chunks:
        chunk_texts = [texts_by_label[label] for label in chunk_labels]
        inputs = prepare_batched_inputs(tokenizer, chunk_texts)
        pad_stats = compute_padding_stats(inputs)
        prepared_chunks.append((chunk_labels, inputs, pad_stats))

    request_metrics: list[RequestMetrics] = []
    generation_calls: list[GenerationCallMetrics] = []
    call_index = 0

    wall_start = time.perf_counter()
    for chunk_labels, inputs, pad_stats in prepared_chunks:
        effective_bs = len(chunk_labels)
        output_ids, gen_time, ttft, tpot, _ = run_fixed_generate(model, inputs)
        padded_w = inputs["input_ids"].shape[1]
        completion = time.perf_counter() - wall_start
        generation_calls.append(
            GenerationCallMetrics(
                call_index=call_index,
                effective_batch_size=effective_bs,
                generation_time_s=gen_time,
                ttft_s=ttft,
                tpot_s=tpot,
                prompt_labels=list(chunk_labels),
                ttft_label=ttft_metric_label(effective_bs),
                tpot_label=tpot_metric_label(effective_bs),
                padding=pad_stats,
            )
        )
        for row, label in enumerate(chunk_labels):
            request_metrics.append(
                RequestMetrics(
                    prompt_label=label,
                    input_tokens=pad_stats.per_row_input_tokens[row],
                    output_tokens=FIXED_OUTPUT_TOKENS,
                    output_token_ids=extract_row_token_ids(output_ids, row, padded_w),
                    completion_latency_s=completion,
                    generation_call_index=call_index,
                )
            )
        call_index += 1
    wall_time_s = time.perf_counter() - wall_start

    assert len(generation_calls) == expected_generation_calls(configuration)
    assert len(request_metrics) == NUM_PROMPTS
    assert {r.prompt_label for r in request_metrics} == set(texts_by_label.keys())
    total_output = sum(r.output_tokens for r in request_metrics)
    assert total_output == TOTAL_OUTPUT_TOKENS_PER_TRIAL
    return request_metrics, generation_calls, wall_time_s


def build_trial_record(
    trial_number: int,
    configuration: ConfigurationId,
    request_metrics: list[RequestMetrics],
    generation_calls: list[GenerationCallMetrics],
    wall_time_s: float,
) -> TrialRecord:
    throughput = TOTAL_OUTPUT_TOKENS_PER_TRIAL / wall_time_s if wall_time_s > 0 else 0.0
    total_pad = sum(c.padding.padding_positions for c in generation_calls)
    total_tensor = sum(c.padding.total_tensor_positions for c in generation_calls)
    trial_frac = total_pad / total_tensor if total_tensor else 0.0
    return TrialRecord(
        trial_number=trial_number,
        configuration=configuration,
        wall_time_s=wall_time_s,
        total_output_tokens=TOTAL_OUTPUT_TOKENS_PER_TRIAL,
        aggregate_throughput_tok_s=throughput,
        total_padding_positions=total_pad,
        total_tensor_input_positions=total_tensor,
        trial_padding_fraction=trial_frac,
        request_metrics=request_metrics,
        generation_calls=generation_calls,
        combined_process_rss_mb=get_combined_process_rss_mb(),
    )


def print_prompt_summary(labeled: list[LabeledPrompt]) -> None:
    print("\n--- Prompts (tokens counted after chat template) ---")
    for p in labeled:
        target = TARGET_INPUT_TOKENS[p.label]
        note = ""
        if p.input_tokens > target:
            note = f" | note: question+template > target ~{target}"
        elif abs(p.input_tokens - target) > 8:
            note = f" | note: nearest achievable to ~{target}"
        print(
            f"  {p.label}: target ~{target} | actual {p.input_tokens} tok | "
            f"question: {QUESTION_BY_LABEL[p.label]!r}{note}"
        )


def print_grouping_and_padding_preview(
    tokenizer: AutoTokenizer,
    texts_by_label: dict[str, str],
) -> None:
    print("\n--- Grouping and padding (prep only, not timed) ---")
    for config in CONFIGURATION_IDS:
        print(f"\n  {CONFIG_DISPLAY[config]}")
        trial_pad = 0
        trial_tensor = 0
        for chunk_idx, chunk_labels in enumerate(CONFIG_CHUNK_LABELS[config]):
            texts = [texts_by_label[l] for l in chunk_labels]
            inputs = prepare_batched_inputs(tokenizer, texts)
            stats = compute_padding_stats(inputs)
            trial_pad += stats.padding_positions
            trial_tensor += stats.total_tensor_positions
            label_detail = ", ".join(
                f"{lbl}: {in_t} in + {pad} pad"
                for lbl, in_t, pad in zip(
                    chunk_labels,
                    stats.per_row_input_tokens,
                    stats.per_row_padding_positions,
                )
            )
            print(
                f"    call {chunk_idx}: batch {len(chunk_labels)} "
                f"[{', '.join(chunk_labels)}] | "
                f"padded width {stats.padded_sequence_width} | "
                f"call padding {stats.padding_positions} / "
                f"{stats.total_tensor_positions} "
                f"({stats.padding_fraction:.1%})"
            )
            print(f"      per row: {label_detail}")
        trial_frac = trial_pad / trial_tensor if trial_tensor else 0.0
        print(
            f"    trial totals: padding {trial_pad} / {trial_tensor} "
            f"positions ({trial_frac:.1%} padding fraction)"
        )


def run_warmup(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    texts_by_label: dict[str, str],
) -> None:
    for configuration in WARMUP_CONFIG_ORDER:
        _ = run_trial_for_configuration(
            model, tokenizer, texts_by_label, configuration
        )


def print_trial_record(record: TrialRecord) -> None:
    print(
        f"  Trial {record.trial_number} — {record.configuration}: "
        f"wall {record.wall_time_s:.3f} s | "
        f"{record.total_output_tokens} tok | "
        f"aggregate {record.aggregate_throughput_tok_s:.2f} tok/s | "
        f"padding {record.total_padding_positions}/{record.total_tensor_input_positions} "
        f"({record.trial_padding_fraction:.1%}) | "
        f"combined RSS {record.combined_process_rss_mb:.1f} MB"
    )
    for call in record.generation_calls:
        ttft = f"{call.ttft_s:.3f} s" if call.ttft_s is not None else "N/A"
        tpot = f"{call.tpot_s:.3f} s" if call.tpot_s is not None else "N/A"
        p = call.padding
        print(
            f"    call {call.call_index} (bs={call.effective_batch_size}, "
            f"{', '.join(call.prompt_labels)}): "
            f"gen {call.generation_time_s:.3f} s | "
            f"width {p.padded_sequence_width} | "
            f"pad {p.padding_positions}/{p.total_tensor_positions} "
            f"({p.padding_fraction:.1%}) | "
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
    texts_by_label: dict[str, str],
) -> list[TrialRecord]:
    records: list[TrialRecord] = []
    assert len(MEASURED_TRIAL_CONFIG_ORDER) == MEASURED_TRIALS
    for trial_number, config_order in enumerate(MEASURED_TRIAL_CONFIG_ORDER, start=1):
        for configuration in config_order:
            reqs, calls, wall = run_trial_for_configuration(
                model, tokenizer, texts_by_label, configuration
            )
            record = build_trial_record(
                trial_number, configuration, reqs, calls, wall
            )
            records.append(record)
            print_trial_record(record)
    return records


def population_std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) >= 2 else 0.0


def compute_config_statistics(
    configuration: ConfigurationId,
    records: list[TrialRecord],
) -> ConfigStatistics:
    subset = [r for r in records if r.configuration == configuration]
    walls = [r.wall_time_s for r in subset]
    throughputs = [r.aggregate_throughput_tok_s for r in subset]
    pad_fracs = [r.trial_padding_fraction for r in subset]
    rss = [r.combined_process_rss_mb for r in subset]
    return ConfigStatistics(
        configuration=configuration,
        wall_time_mean_s=statistics.mean(walls),
        wall_time_median_s=statistics.median(walls),
        wall_time_pstdev_s=population_std(walls),
        throughput_mean_tok_s=statistics.mean(throughputs),
        throughput_median_tok_s=statistics.median(throughputs),
        throughput_pstdev_s=population_std(throughputs),
        padding_fraction_mean=statistics.mean(pad_fracs),
        padding_fraction_median=statistics.median(pad_fracs),
        padding_fraction_pstdev=population_std(pad_fracs),
        rss_mean_mb=statistics.mean(rss),
        rss_median_mb=statistics.median(rss),
        rss_pstdev_mb=population_std(rss),
    )


def print_config_statistics(stats: ConfigStatistics, n: int) -> None:
    print(f"\n  {CONFIG_DISPLAY[stats.configuration]} ({n} trials)")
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
        f"    Trial padding fraction — mean: {stats.padding_fraction_mean:.1%} | "
        f"median: {stats.padding_fraction_median:.1%} | "
        f"population std dev: {stats.padding_fraction_pstdev:.1%}"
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
    print(
        f"  NUM_THREADS: {NUM_THREADS} | tokens per trial: "
        f"{TOTAL_OUTPUT_TOKENS_PER_TRIAL}"
    )

    stats_map = {
        cfg: compute_config_statistics(cfg, records) for cfg in CONFIGURATION_IDS
    }
    for cfg in CONFIGURATION_IDS:
        n = sum(1 for r in records if r.configuration == cfg)
        print_config_statistics(stats_map[cfg], n)

    base = stats_map["bs1"].throughput_mean_tok_s
    if base > 0:
        print("\n  Mean throughput vs batch size 1:")
        for cfg in ("bs2_matched", "bs2_mixed", "bs4"):
            ratio = stats_map[cfg].throughput_mean_tok_s / base
            pad = stats_map[cfg].padding_fraction_mean
            print(
                f"    {cfg}: {ratio:.3f}x throughput | "
                f"mean padding fraction {pad:.1%}"
            )
    print(separator)


def main() -> None:
    args = parse_args()
    print(f"Model: {MODEL_ID} | CPU FP32 | configurations: {CONFIGURATION_IDS}")
    print(
        f"Fixed {FIXED_OUTPUT_TOKENS} new tokens per request | "
        f"{TOTAL_OUTPUT_TOKENS_PER_TRIAL} tokens per trial"
    )

    tokenizer, model, load_time_s = load_tokenizer_and_model()
    print(f"Model load time: {load_time_s:.3f} s")

    labeled = build_labeled_prompts(tokenizer)
    texts_by_label = prompt_text_map(labeled)
    print_prompt_summary(labeled)
    print_grouping_and_padding_preview(tokenizer, texts_by_label)

    if args.single:
        for cfg in CONFIGURATION_IDS:
            reqs, calls, wall = run_trial_for_configuration(
                model, tokenizer, texts_by_label, cfg
            )
            print_trial_record(
                build_trial_record(1, cfg, reqs, calls, wall)
            )
        return

    print(
        f"\nWarm-up ({WARMUP_ITERATIONS_PER_CONFIG} per configuration, discarded)..."
    )
    run_warmup(model, tokenizer, texts_by_label)
    print("Warm-up complete.")

    print("\nMeasured trials (rotating configuration order):")
    records = run_measured_benchmark(model, tokenizer, texts_by_label)
    print_summary(load_time_s, records)


if __name__ == "__main__":
    main()