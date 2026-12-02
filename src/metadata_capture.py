import platform
import sys
import json
import datetime
import subprocess

import torch
import transformers
import psutil


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True
        ).strip()
    except Exception:
        return None


def capture_metadata(experiment_config=None):
    metadata = {
        "timestamp": datetime.datetime.now().isoformat(),

        # System
        "platform": platform.platform(),
        "os": platform.system(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "total_ram_gb": round(
            psutil.virtual_memory().total / (1024 ** 3), 2
        ),

        # Runtime
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "psutil_version": psutil.__version__,

        # Inference environment
        "device": "CPU",
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),

        # Project
        "git_commit": get_git_commit(),

        # Experiment configuration
        "experiment_config": experiment_config or {},
    }

    return metadata


if __name__ == "__main__":
    metadata = capture_metadata({
        "experiment": "metadata_capture_test",
        "model": "SmolLM2-360M-Instruct",
        "precision": "FP32",
        "batch_size": 2,
        "max_new_tokens": 64,
        "num_threads": 1,
        "warmup_runs": 2,
        "measured_trials": 5
    })

    print(json.dumps(metadata, indent=4))

    with open("results/system_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nMetadata saved to results/system_metadata.json")