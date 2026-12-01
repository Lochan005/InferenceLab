"""
Minimal CPU inference script for SmolLM2-360M-Instruct.

Run from the project root (after installing requirements):

    python src/first_inference.py
    python src/first_inference.py --prompt "What is machine learning?"
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

# --- Configuration -----------------------------------------------------------

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cpu"
DTYPE = torch.float32
MAX_NEW_TOKENS = 64


class TimingStreamer(BaseStreamer):
    """
    Records wall-clock time at each generated token via `generate()`'s streamer hook.

    In Transformers 5.x the first `put()` receives the input prompt; we skip it and
    timestamp only completion tokens.
    """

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
class InferenceMetrics:
    """Numbers collected during one inference run."""

    load_time_s: float
    generation_time_s: float
    input_tokens: int
    output_tokens: int
    tokens_per_second: float
    ram_mb: float
    ttft_s: float | None
    tpot_s: float | None


def parse_args() -> argparse.Namespace:
    """Read an optional prompt from the command line."""
    parser = argparse.ArgumentParser(
        description="Run greedy CPU inference with SmolLM2-360M-Instruct.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="User message. If omitted, you will be asked to type one.",
    )
    return parser.parse_args()


def get_user_prompt(cli_prompt: str | None) -> str:
    """Use the CLI prompt or ask interactively."""
    if cli_prompt is not None and cli_prompt.strip():
        return cli_prompt.strip()
    return input("Enter your prompt: ").strip()


def get_process_ram_mb() -> float:
    """Current resident set size (RSS) for this Python process, in megabytes."""
    rss_bytes = psutil.Process().memory_info().rss
    return rss_bytes / (1024 * 1024)


def load_tokenizer_and_model() -> tuple[AutoTokenizer, AutoModelForCausalLM, float]:
    """
    Download (if needed) and load the tokenizer and model on CPU in FP32.

    Returns the loaded objects and how long loading took, in seconds.
    """
    load_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=DTYPE,
    )
    model.to(DEVICE)
    model.eval()

    load_time_s = time.perf_counter() - load_start
    return tokenizer, model, load_time_s


def prepare_model_inputs(
    tokenizer: AutoTokenizer,
    user_prompt: str,
) -> dict[str, torch.Tensor]:
    """
    Wrap the user text in the model's chat format and tokenize it.

    add_generation_prompt=True appends the tokens that tell the model
    it should start writing an assistant reply.
    """
    messages = [{"role": "user", "content": user_prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    # apply_chat_template may return a plain tensor or a BatchEncoding-like dict.
    if isinstance(inputs, torch.Tensor):
        inputs = {"input_ids": inputs}
    return {key: value.to(DEVICE) for key, value in inputs.items()}


def generate_response(
    model: AutoModelForCausalLM,
    inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, float, int, float, list[float]]:
    """
    Greedy decoding: always pick the highest-probability next token.

    Returns the full token sequence (prompt + completion), generation time,
    prompt length, generation start time, and per-token timestamps.
    """
    input_length = inputs["input_ids"].shape[-1]
    timing_streamer = TimingStreamer()

    gen_start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            streamer=timing_streamer,
        )
    generation_time_s = time.perf_counter() - gen_start

    output_tokens = int(output_ids.shape[-1] - input_length)
    assert len(timing_streamer.token_timestamps) == output_tokens, (
        f"Expected {output_tokens} token timestamps, "
        f"got {len(timing_streamer.token_timestamps)}"
    )

    return (
        output_ids,
        generation_time_s,
        input_length,
        gen_start,
        timing_streamer.token_timestamps,
    )


def decode_new_tokens(
    tokenizer: AutoTokenizer,
    output_ids: torch.Tensor,
    input_length: int,
) -> str:
    """Turn only the newly generated tokens into readable text."""
    new_token_ids = output_ids[0, input_length:]
    return tokenizer.decode(new_token_ids, skip_special_tokens=True)


def build_metrics(
    load_time_s: float,
    generation_time_s: float,
    input_tokens: int,
    output_tokens: int,
    gen_start: float,
    token_timestamps: list[float],
) -> InferenceMetrics:
    """Compute derived metrics such as tokens per second, TTFT, TPOT, and RAM usage."""
    if generation_time_s > 0:
        tokens_per_second = output_tokens / generation_time_s
    else:
        tokens_per_second = 0.0

    ttft_s: float | None = None
    if token_timestamps:
        ttft_s = token_timestamps[0] - gen_start

    tpot_s: float | None = None
    if output_tokens >= 2 and ttft_s is not None:
        tpot_s = (generation_time_s - ttft_s) / (output_tokens - 1)

    return InferenceMetrics(
        load_time_s=load_time_s,
        generation_time_s=generation_time_s,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tokens_per_second=tokens_per_second,
        ram_mb=get_process_ram_mb(),
        ttft_s=ttft_s,
        tpot_s=tpot_s,
    )


def print_results(response: str, metrics: InferenceMetrics) -> None:
    """Show the model output and timing summary in a readable layout."""
    separator = "=" * 60
    print(f"\n{separator}")
    print("GENERATED RESPONSE")
    print(separator)
    print(response)
    print(f"\n{separator}")
    print("METRICS")
    print(separator)
    print(f"  Model load time:     {metrics.load_time_s:.3f} s")
    print(f"  Generation time:     {metrics.generation_time_s:.3f} s")
    print(f"  Input tokens:        {metrics.input_tokens}")
    print(f"  Output tokens:       {metrics.output_tokens}")
    print(f"  Tokens per second:   {metrics.tokens_per_second:.2f}")
    print(f"  Process RAM (RSS):   {metrics.ram_mb:.1f} MB")
    if metrics.ttft_s is not None:
        print(f"  TTFT:                {metrics.ttft_s:.3f} s")
    else:
        print("  TTFT:                N/A")
    if metrics.tpot_s is not None:
        print(f"  TPOT:                {metrics.tpot_s:.3f} s")
    else:
        print("  TPOT:                N/A")
    print(separator)


def main() -> None:
    args = parse_args()
    user_prompt = get_user_prompt(args.prompt)
    if not user_prompt:
        print("No prompt provided. Exiting.")
        return

    print(f"\nModel: {MODEL_ID}")
    print(f"Device: {DEVICE} | dtype: FP32 | max new tokens: {MAX_NEW_TOKENS}")
    print("Loading tokenizer and model (first run may download weights)...")

    tokenizer, model, load_time_s = load_tokenizer_and_model()

    inputs = prepare_model_inputs(tokenizer, user_prompt)
    input_tokens = int(inputs["input_ids"].shape[-1])

    print("Generating...")
    (
        output_ids,
        generation_time_s,
        input_length,
        gen_start,
        token_timestamps,
    ) = generate_response(model, inputs)
    output_tokens = int(output_ids.shape[-1] - input_length)

    response = decode_new_tokens(tokenizer, output_ids, input_length)
    metrics = build_metrics(
        load_time_s=load_time_s,
        generation_time_s=generation_time_s,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        gen_start=gen_start,
        token_timestamps=token_timestamps,
    )
    print_results(response, metrics)


if __name__ == "__main__":
    main()
