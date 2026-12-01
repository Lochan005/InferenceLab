# InferenceLab

InferenceLab is a **CPU-first** platform for benchmarking and optimizing LLM inference on modest hardware. The goal is to measure latency, throughput, and memory use under controlled settings, then iterate on configuration and runtime choices without requiring a GPU.

## Objectives

- Run reproducible inference benchmarks with clear configuration and recorded results.
- Stay lightweight enough for an **8 GB RAM** laptop (integrated graphics, CPU-only PyTorch).
- Start with **Hugging Face Transformers** and a small instruct model: `HuggingFaceTB/SmolLM2-360M-Instruct`.
- Grow modularly: loaders, runners, metrics, and optimizers added milestone by milestone.

## Layout

| Path | Role |
|------|------|
| `src/inferencelab/` | Application code (package root). |
| `benchmarks/` | Benchmark scenarios, scripts, and prompt fixtures. |
| `results/` | Run outputs (ignored by git except `.gitkeep`). |
| `configs/` | YAML profiles for models and benchmark parameters. |
| `tests/` | Unit and smoke tests (no model download required for initial tests). |

## Development environment

- Windows 11, Python 3.11
- PyTorch **CPU** build (install separately per [PyTorch docs](https://pytorch.org/get-started/locally/))
- Dependencies listed in `requirements.txt` — **not installed by this scaffold**

## Getting started (later milestones)

1. Create a virtual environment and install dependencies from `requirements.txt` (use the CPU wheel index for PyTorch).
2. Implement loading and inference in `src/inferencelab/`.
3. Add benchmark entrypoints under `benchmarks/` and write artifacts to `results/`.
4. Validate each step with `pytest` before moving on.

## License

TBD.
