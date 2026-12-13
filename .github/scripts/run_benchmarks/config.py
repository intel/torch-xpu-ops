"""Shared configuration: types, constants, and mutable global settings."""

import os
import platform
import threading
from dataclasses import dataclass

IS_WINDOWS = platform.system() == "Windows"


@dataclass
class TestTask:
    """A single benchmark task to execute."""

    suite: str
    dt: str
    mode: str
    scenario: str
    model: str
    quant: str = ""
    backend: str = "default"


# Valid parameter sets
VALID_SUITES: set[str] = {"huggingface", "timm_models", "torchbench", "pt2e"}
VALID_DT: set[str] = {"float32", "bfloat16", "float16", "amp_bf16", "amp_fp16", "int8"}
VALID_MODES: set[str] = {"inference", "training"}
VALID_SCENARIOS: set[str] = {"accuracy", "performance"}

# Per-suite dtype support: pt2e only runs float32/int8; int8 is pt2e-only.
PT2E_DT: set[str] = {"float32", "int8"}
INDUCTOR_DT: set[str] = VALID_DT - {"int8"}

# Inductor backend variants. Each maps to the extra CLI flags and/or env vars it
# contributes to an inductor-suite command; pt2e ignores the backend selection.
VALID_BACKENDS: set[str] = {
    "default",
    "dynamic",
    "cpp_wrapper",
    "freezing",
    "aot_inductor",
    "inductor_deterministic_perf",
}
BACKEND_FLAGS: dict[str, list[str]] = {
    "default": ["--backend=inductor"],
    "dynamic": ["--backend=inductor", "--dynamic-shapes", "--dynamic-batch-only"],
    "cpp_wrapper": ["--backend=inductor"],
    "freezing": ["--backend=inductor", "--freezing"],
    "aot_inductor": ["--export-aot-inductor"],
    "inductor_deterministic_perf": ["--backend=inductor", "--deterministic"],
}
BACKEND_ENV: dict[str, dict[str, str]] = {
    "cpp_wrapper": {"TORCHINDUCTOR_CPP_WRAPPER": "1"},
}

# GPU memory monitoring settings (mutable at runtime via CLI args)
gpu_memory_threshold: float = 1.0
gpu_memory_monitor_enabled: bool = True

# Maximum wall-clock time (seconds) a single task's process may run before the
# monitor kills it. Mutable at runtime via the --task-timeout CLI arg.
task_timeout_seconds: int = 3600

# Cooldown (seconds) after killing a faulted/OOM/timed-out benchmark subprocess so
# the kernel xe/i915 driver finishes async DRM fd close and BCS VRAM teardown
# before the replacement worker initializes the same GPU.
worker_restart_cooldown_seconds: float = 2.0

# A task killed by an error pattern / memory threshold / timeout is put back in
# the pool and rerun on another GPU at most this many times (XPU_PATTERN_RERUNS).
pattern_reruns: int = (
    max(0, int(os.environ["XPU_PATTERN_RERUNS"]))
    if os.environ.get("XPU_PATTERN_RERUNS", "").strip().isdigit()
    else 2
)

# Patterns that trigger process kill when detected in output or GPU metrics.
# Text patterns are matched case-insensitively; "Memory>N" triggers GPU memory
# utilisation polling with threshold N.
error_patterns: list[str] = [
    "out of memory",
    "OutOfMemory",
    "UR_RESULT_ERROR",
    f"Memory>{gpu_memory_threshold}",
]

# Thread-safe lock for CSV file writes
csv_lock = threading.Lock()
