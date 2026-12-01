from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from quantization_benchmark import (
    MODEL_ID,
    DEVICE,
    load_tokenizer_and_fp32_model,
    build_int8_model,
    audit_quantized_model,
    print_quantization_audit,
    verify_tied_embeddings,
    prepare_single_prompt_inputs,
)

MAX_NEW_TOKENS = 128

EVALUATION_PROMPTS = [
    {
        "id": "P1",
        "category": "factual",
        "prompt": "What is the capital of France? Answer in one sentence.",
    },
    {
        "id": "P2",
        "category": "explanation",
        "prompt": "Explain why the sky appears blue in simple terms.",
    },
    {
        "id": "P3",
        "category": "reasoning",
        "prompt": "A farmer has 17 sheep. All but 9 run away. How many sheep remain?",
    },
    {
        "id": "P4",
        "category": "instruction_following",
        "prompt": "Give exactly three benefits of regular exercise as a numbered list.",
    },
    {
        "id": "P5",
        "category": "coding",
        "prompt": "Write a Python function that returns the factorial of a non-negative integer.",
    },
]


def generate_response(model, tokenizer, prompt):
    inputs = prepare_single_prompt_inputs(tokenizer, prompt)

    start = time.perf_counter()

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
        )

    elapsed = time.perf_counter() - start

    input_length = inputs["input_ids"].shape[-1]
    generated_ids = output_ids[0, input_length:]

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    output_tokens = len(generated_ids)

    return {
        "response": response,
        "input_tokens": input_length,
        "output_tokens": output_tokens,
        "generation_time_s": round(elapsed, 3),
        "tokens_per_second": round(
            output_tokens / elapsed if elapsed > 0 else 0,
            2,
        ),
    }


def main():
    print("=" * 60)
    print("EOS-ENABLED FP32 vs INT8 QUALITY EVALUATION")
    print("=" * 60)

    print(f"Model: {MODEL_ID}")
    print(f"Maximum new tokens: {MAX_NEW_TOKENS}")
    print("EOS stopping: ENABLED")
    print("Decoding: Greedy / deterministic")

    tokenizer, fp32_model, load_time = (
        load_tokenizer_and_fp32_model()
    )

    print(f"\nFP32 model loaded in {load_time:.2f}s")

    int8_model, conversion_time = build_int8_model(fp32_model)

    print(f"INT8 conversion completed in {conversion_time:.2f}s")

    audit = audit_quantized_model(fp32_model, int8_model)
    print_quantization_audit(audit)

    verify_tied_embeddings(fp32_model, "FP32")
    verify_tied_embeddings(int8_model, "INT8")

    models = {
        "fp32": fp32_model,
        "int8": int8_model,
    }

    results = []

    for prompt_item in EVALUATION_PROMPTS:
        print("\n" + "=" * 60)
        print(f"{prompt_item['id']} | {prompt_item['category']}")
        print(f"Prompt: {prompt_item['prompt']}")
        print("=" * 60)

        for precision, model in models.items():
            print(f"\n--- {precision.upper()} ---")

            metrics = generate_response(
                model,
                tokenizer,
                prompt_item["prompt"],
            )

            print(metrics["response"])
            print(
                f"\nTokens: {metrics['output_tokens']} | "
                f"Time: {metrics['generation_time_s']}s | "
                f"Throughput: {metrics['tokens_per_second']} tok/s"
            )

            results.append(
                {
                    "prompt_id": prompt_item["id"],
                    "category": prompt_item["category"],
                    "prompt": prompt_item["prompt"],
                    "precision": precision,
                    **metrics,
                }
            )

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "eos_quality_results.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"Results saved to: {output_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()