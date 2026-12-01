import gc
import os
import threading
import time
import statistics
from dataclasses import dataclass

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# =========================
# CONFIGURATION
# =========================

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"

NUM_THREADS = 1
MAX_NEW_TOKENS = 64
MEMORY_SAMPLE_INTERVAL = 0.1  # 100 ms

WARMUP_RUNS = 2
MEASURED_TRIALS = 5

PROMPT = (
    "Explain how an AI language model generates text, "
    "using a simple example."
)


# =========================
# DATA STRUCTURE
# =========================

@dataclass
class MemoryTrial:
    generation_time: float
    output_tokens: int
    baseline_rss_mb: float
    inference_start_rss_mb: float
    peak_rss_mb: float
    final_rss_mb: float
    memory_delta_mb: float
    peak_delta_mb: float


# =========================
# MEMORY MONITOR
# =========================

class MemoryMonitor:

    def __init__(self, interval=MEMORY_SAMPLE_INTERVAL):
        self.process = psutil.Process(os.getpid())
        self.interval = interval

        self.running = False
        self.thread = None

        self.peak_rss = 0
        self.samples = []

    def sample_memory(self):
        rss = self.process.memory_info().rss / (1024 ** 2)

        self.samples.append(rss)
        self.peak_rss = max(self.peak_rss, rss)

    def start(self):
        self.running = True
        self.samples = []

        self.sample_memory()

        self.thread = threading.Thread(
            target=self._monitor,
            daemon=True
        )

        self.thread.start()

    def _monitor(self):
        while self.running:
            self.sample_memory()
            time.sleep(self.interval)

    def stop(self):
        self.running = False

        if self.thread is not None:
            self.thread.join()

        self.sample_memory()

    @property
    def peak_memory_mb(self):
        return self.peak_rss


# =========================
# MODEL SETUP
# =========================

def load_model():

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading FP32 model...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32
    )

    model.eval()

    return tokenizer, model


# =========================
# INFERENCE
# =========================

def generate(model, tokenizer):

    inputs = tokenizer(
        PROMPT,
        return_tensors="pt"
    )

    input_tokens = inputs["input_ids"].shape[1]

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=tokenizer.eos_token_id
        )

    output_tokens = output.shape[1] - input_tokens

    return output, output_tokens


# =========================
# BENCHMARK
# =========================

def run_trial(model, tokenizer):

    process = psutil.Process(os.getpid())

    baseline_rss = (
        process.memory_info().rss / (1024 ** 2)
    )

    # Memory immediately before inference
    inference_start_rss = (
        process.memory_info().rss / (1024 ** 2)
    )

    monitor = MemoryMonitor()

    monitor.start()

    start_time = time.perf_counter()

    output, output_tokens = generate(
        model,
        tokenizer
    )

    generation_time = time.perf_counter() - start_time

    monitor.stop()

    final_rss = (
        process.memory_info().rss / (1024 ** 2)
    )

    peak_rss = monitor.peak_memory_mb

    memory_delta = final_rss - baseline_rss

    peak_delta = peak_rss - inference_start_rss

    return MemoryTrial(
        generation_time=generation_time,
        output_tokens=output_tokens,
        baseline_rss_mb=baseline_rss,
        inference_start_rss_mb=inference_start_rss,
        peak_rss_mb=peak_rss,
        final_rss_mb=final_rss,
        memory_delta_mb=memory_delta,
        peak_delta_mb=peak_delta
    )


# =========================
# RESULTS
# =========================

def print_trial_results(trial, trial_number):

    throughput = (
        trial.output_tokens / trial.generation_time
    )

    print(f"\nTrial {trial_number}")
    print("-" * 40)

    print(
        f"Generation time: "
        f"{trial.generation_time:.3f}s"
    )

    print(
        f"Output tokens: "
        f"{trial.output_tokens}"
    )

    print(
        f"Throughput: "
        f"{throughput:.2f} tokens/sec"
    )

    print(
        f"Baseline RSS: "
        f"{trial.baseline_rss_mb:.2f} MB"
    )

    print(
        f"Inference-start RSS: "
        f"{trial.inference_start_rss_mb:.2f} MB"
    )

    print(
        f"Peak RSS: "
        f"{trial.peak_rss_mb:.2f} MB"
    )

    print(
        f"Final RSS: "
        f"{trial.final_rss_mb:.2f} MB"
    )

    print(
        f"Memory delta: "
        f"{trial.memory_delta_mb:.2f} MB"
    )

    print(
        f"Peak memory delta: "
        f"{trial.peak_delta_mb:.2f} MB"
    )


# =========================
# MAIN
# =========================

def main():

    torch.set_num_threads(NUM_THREADS)

    print("=" * 60)
    print("PEAK MEMORY BENCHMARK")
    print("=" * 60)

    process = psutil.Process(os.getpid())

    initial_rss = (
        process.memory_info().rss / (1024 ** 2)
    )

    print(
        f"\nInitial process RSS: "
        f"{initial_rss:.2f} MB"
    )

    tokenizer, model = load_model()

    model_loaded_rss = (
        process.memory_info().rss / (1024 ** 2)
    )

    print(
        f"\nModel-loaded RSS: "
        f"{model_loaded_rss:.2f} MB"
    )

    # Warmup
    print("\nRunning warmup...")

    for i in range(WARMUP_RUNS):

        generate(model, tokenizer)

        print(
            f"Warmup {i + 1}/{WARMUP_RUNS} completed"
        )

    gc.collect()

    print("\nStarting measured trials...")

    trials = []

    for i in range(MEASURED_TRIALS):

        trial = run_trial(model, tokenizer)

        trials.append(trial)

        print_trial_results(
            trial,
            i + 1
        )

    # =========================
    # SUMMARY
    # =========================

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    mean_peak_rss = statistics.mean(
        t.peak_rss_mb for t in trials
    )

    median_peak_rss = statistics.median(
        t.peak_rss_mb for t in trials
    )

    mean_peak_delta = statistics.mean(
        t.peak_delta_mb for t in trials
    )

    mean_generation_time = statistics.mean(
        t.generation_time for t in trials
    )

    mean_throughput = statistics.mean(
        t.output_tokens / t.generation_time
        for t in trials
    )

    print(
        f"\nMean peak RSS: "
        f"{mean_peak_rss:.2f} MB"
    )

    print(
        f"Median peak RSS: "
        f"{median_peak_rss:.2f} MB"
    )

    print(
        f"Mean peak memory increase: "
        f"{mean_peak_delta:.2f} MB"
    )

    print(
        f"Mean generation time: "
        f"{mean_generation_time:.3f}s"
    )

    print(
        f"Mean throughput: "
        f"{mean_throughput:.2f} tokens/sec"
    )

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()