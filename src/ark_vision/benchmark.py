"""Measure model inference and collect experiment records into a CSV."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from pathlib import Path
from time import perf_counter
from typing import Any

import torch


def measure_inference(
    predict: Callable[[Any], Any],
    make_inputs: Callable[[int, int, torch.device], Any],
    *,
    device: torch.device | str,
    image_size: int,
    batch_sizes: Iterable[int],
    warmup: int,
    iterations: int,
    precision: str,
    precision_context: Callable[[], AbstractContextManager[Any]],
    observe: Callable[[Any], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Measure warmed, resident-input forwards in eval mode supplied by the caller.

    Latency synchronizes each forward. Sustained throughput uses a separate window
    with synchronization only at its boundaries. CUDA peaks include the model,
    inputs, and any allocations retained by the warmed forward.
    """
    device = torch.device(device)
    is_cuda = device.type == "cuda"
    if not is_cuda and (device.type != "cpu" or precision != "fp32"):
        raise ValueError("Inference benchmarking supports CUDA or CPU with fp32.")

    batch_sizes = tuple(batch_sizes)
    if not batch_sizes or any(batch_size < 1 for batch_size in batch_sizes):
        raise ValueError("Provide at least one positive batch size.")
    if image_size < 1 or warmup < 0 or iterations < 1:
        raise ValueError("Use a positive image size and iteration count, and a nonnegative warmup.")

    device_name = "CPU"
    device_total_memory_mib = None
    if is_cuda:
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(device)
        device_name = properties.name
        device_total_memory_mib = properties.total_memory / 2**20

    measurements = []
    with torch.inference_mode():
        for batch_size in batch_sizes:
            if is_cuda:
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
            inputs = make_inputs(batch_size, image_size, device)
            with precision_context():
                for _ in range(warmup):
                    predict(inputs)

                if is_cuda:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)

                latencies_ms = _latencies_ms(predict, inputs, device, iterations)
                if is_cuda:
                    torch.cuda.synchronize(device)

                started = perf_counter()
                for _ in range(iterations):
                    predict(inputs)
                if is_cuda:
                    torch.cuda.synchronize(device)
                elapsed = perf_counter() - started

                peak_allocated_mib = None
                peak_reserved_mib = None
                if is_cuda:
                    peak_allocated_mib = torch.cuda.max_memory_allocated(device) / 2**20
                    peak_reserved_mib = torch.cuda.max_memory_reserved(device) / 2**20
                observations = observe(inputs) if observe is not None else {}

            measurements.append(
                {
                    "device": str(device),
                    "device_name": device_name,
                    "device_total_memory_mib": device_total_memory_mib,
                    "image_size": image_size,
                    "batch_size": batch_size,
                    "precision": precision,
                    "warmup": warmup,
                    "iterations": iterations,
                    "latency_p50_ms": _percentile(latencies_ms, 0.50),
                    "latency_p95_ms": _percentile(latencies_ms, 0.95),
                    "images_per_second": batch_size * iterations / elapsed,
                    "peak_allocated_mib": peak_allocated_mib,
                    "peak_reserved_mib": peak_reserved_mib,
                    **observations,
                }
            )
            del inputs
    return measurements


def _latencies_ms(
    predict: Callable[[Any], Any], inputs: Any, device: torch.device, iterations: int
) -> list[float]:
    samples = []
    if device.type == "cuda":
        stream = torch.cuda.current_stream(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(iterations):
            start.record(stream)
            predict(inputs)
            end.record(stream)
            end.synchronize()
            samples.append(start.elapsed_time(end))
    else:
        for _ in range(iterations):
            start_time = perf_counter()
            predict(inputs)
            samples.append((perf_counter() - start_time) * 1000)
    return sorted(samples)


def _percentile(sorted_samples: list[float], fraction: float) -> float:
    index = fraction * (len(sorted_samples) - 1)
    lower = int(index)
    upper = min(lower + 1, len(sorted_samples) - 1)
    return sorted_samples[lower] + (sorted_samples[upper] - sorted_samples[lower]) * (index - lower)


def write_comparison(runs_dir: Path, output: Path) -> int:
    """Write separate quality and performance rows that can be matched by run_id.

    Keeping both row types preserves runs with only one artifact and keeps every
    batch size from each benchmark. Missing values are empty CSV cells.
    """
    rows = []
    sources = sorted(
        [(path, "quality") for path in runs_dir.rglob("summary.json")]
        + [(path, "quality") for path in runs_dir.rglob("evaluation-*.json")]
        + [(path, "performance") for path in runs_dir.rglob("benchmark*.json")]
    )
    for path, row_type in sources:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object in {path}")

        measurements = record.pop("measurements", [{}])
        if not isinstance(measurements, list) or any(
            not isinstance(measurement, dict) for measurement in measurements
        ):
            raise ValueError(f"Expected an array of measurement objects in {path}")

        for measurement in measurements:
            rows.append(
                {
                    **record,
                    **measurement,
                    "row_type": row_type,
                    "source_file": path.relative_to(runs_dir).as_posix(),
                }
            )

    fields = ["row_type", "run_id", "task", "backbone", "size", "seed", "checkpoint", "source_file"]
    extras = {key for row in rows for key in row}.difference(fields)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + sorted(extras))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                    for key, value in row.items()
                }
            )
    return len(rows)
