"""Measure end-to-end BF16 ImageNet training at several physical batch sizes."""

import argparse
import gc
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from ark_vision.config import experiment_from_dict, read_config
from ark_vision.workflow import (
    MIB,
    build_backbone,
    build_optimizer,
    build_task,
    device_and_precision,
    read_checkpoint,
    router_objective,
    seed_everything,
    update_router_budget,
    write_json,
)


def train_step(task, backbone, batch, optimizer, cfg, device, precision_context):
    with precision_context():
        task_loss = task.train_batch(batch, device)
    router = router_objective(backbone, cfg.model, task_loss)
    loss = task_loss + router[0]
    loss.backward()
    if cfg.training.grad_clip > 0:
        nn.utils.clip_grad_norm_(backbone.parameters(), cfg.training.grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    update_router_budget(backbone, cfg.model, router[-1].detach())
    return loss.detach().float()


def run_trial(cfg, dataset, indices, state, batch_size, warmup, measured, device, precision_context):
    seed_everything(cfg.training.seed)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    free_before, _ = torch.cuda.mem_get_info(device)
    backbone = build_backbone(cfg)
    if state is not None:
        backbone.load_state_dict(state)
    backbone.to(device).train()
    backbone.collect_routing = True
    task = build_task(cfg, backbone)
    optimizer = build_optimizer(task.model, cfg.training)
    generator = torch.Generator().manual_seed(cfg.training.seed)
    loader = DataLoader(
        Subset(dataset, indices[:batch_size * (warmup + measured)]),
        batch_size=batch_size, num_workers=cfg.data.workers, pin_memory=True,
        generator=generator, drop_last=True,
    )
    batches = iter(loader)
    loss_total = torch.zeros((), device=device)
    started = None
    if measured == 0:
        print(f"Batch {batch_size} fresh: checking {warmup} full optimizer steps", flush=True)
    for index in range(warmup + measured):
        if index == warmup:
            torch.cuda.synchronize(device)
            print(f"Batch {batch_size} reference: measuring {measured} full optimizer steps", flush=True)
            started = perf_counter()
        loss = train_step(task, backbone, next(batches), optimizer, cfg, device, precision_context)
        loss_total += loss
        measured_done = index + 1 - warmup
        if measured_done > 0 and (measured_done % 32 == 0 or measured_done == measured):
            print(f"Batch {batch_size} reference step {measured_done}/{measured}", flush=True)
    torch.cuda.synchronize(device)
    seconds = perf_counter() - started if started is not None else None
    free_after, _ = torch.cuda.mem_get_info(device)
    loss_mean = loss_total.item() / (warmup + measured)
    if not math.isfinite(loss_mean):
        raise FloatingPointError("Non-finite training objective during the batch sweep.")
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
        "driver_free_before_mib": free_before / MIB,
        "driver_free_after_mib": free_after / MIB,
        "mean_objective": loss_mean,
        "seconds": seconds,
    }


def measure_candidate(cfg, dataset, indices, weights, batch_size, warmup, measured,
                      device, precision_context, headroom):
    record = {"batch_size": batch_size, "measured_batches": measured, "measured_images": batch_size * measured}
    trial = "fresh"
    try:
        record[trial] = run_trial(cfg, dataset, indices, None, batch_size, 2, 0, device, precision_context)
        gc.collect()
        trial = "reference"
        record[trial] = run_trial(
            cfg, dataset, indices, weights, batch_size, warmup, measured, device, precision_context,
        )
        record["images_per_second"] = record["measured_images"] / record[trial]["seconds"]
        for field in ("peak_allocated_mib", "peak_reserved_mib"):
            record[field] = max(record["fresh"][field], record["reference"][field])
        record["driver_headroom_mib"] = min(
            record["fresh"]["driver_free_after_mib"], record["reference"]["driver_free_after_mib"],
        )
        record["status"] = "ok" if record["driver_headroom_mib"] >= headroom else "low_headroom"
    except torch.cuda.OutOfMemoryError as error:
        record.update(status="out_of_memory", failed_trial=trial, error=str(error))
    except FloatingPointError as error:
        record.update(status="non_finite", failed_trial=trial, error=str(error))
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64, 96, 128, 192, 256, 384, 512])
    parser.add_argument("--target-images", type=int, default=2048)
    parser.add_argument("--min-headroom-mib", type=int, default=2048)
    args = parser.parse_args()
    sizes = sorted(set(args.batch_sizes))
    if sizes[0] < 1 or args.target_images < 1 or args.min_headroom_mib < 0:
        parser.error("Batch sizes and target images must be positive and headroom must be nonnegative.")

    cfg = read_config(args.config)
    cfg.validate()
    if (cfg.task, cfg.model.family, cfg.model.router, cfg.training.precision) != (
        "classification", "ark", "learned", "bf16",
    ):
        parser.error("Use an ImageNet classification config with learned Ark in BF16.")
    cfg.training.accumulation = 1
    device, precision_context = device_and_precision("cuda", "bf16")
    checkpoint = read_checkpoint(args.reference_checkpoint)
    reference = experiment_from_dict(checkpoint["config"])
    if (reference.task != cfg.task or reference.model != cfg.model
            or reference.data.image_size != cfg.data.image_size or reference.data.num_classes != cfg.data.num_classes):
        parser.error("The reference checkpoint must match the task, model, image size, and class count.")
    weights = checkpoint["model"]
    folder_task = build_task(cfg, None)
    folder_task.class_to_idx = checkpoint.get("class_to_idx")
    # Build the full ImageFolder index once with the production augmentation and split checks.
    dataset = folder_task._loader(train=True).dataset
    report = {
        "status": "running", "selected_batch_size": None, "candidates": [],
        "device_name": torch.cuda.get_device_name(device),
        "device_total_memory_mib": torch.cuda.get_device_properties(device).total_memory / MIB,
        "reference_checkpoint": str(args.reference_checkpoint), "reference_epoch": checkpoint["epoch"],
        "precision": "bf16", "accumulation": 1, "seed": cfg.training.seed,
        "image_size": cfg.data.image_size, "min_headroom_mib": args.min_headroom_mib,
    }
    del checkpoint
    warmup = 2
    measured = {size: max(8, math.ceil(args.target_images / size)) for size in sizes}
    count = max(size * (measured[size] + warmup) for size in sizes)
    if count > len(dataset):
        parser.error(f"Sweep requires {count:,} train images; found {len(dataset):,}.")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(cfg.training.seed))[:count].tolist()
    write_json(args.output, report)
    print(f"Batch sweep: {len(sizes)} candidates, real ImageNet images, BF16, one optimizer step per batch", flush=True)
    for index, size in enumerate(sizes, start=1):
        print(f"Batch sweep {index}/{len(sizes)}: testing batch {size}", flush=True)
        cfg.training.batch_size = size
        row = measure_candidate(
            cfg, dataset, indices, weights, size, warmup, measured[size],
            device, precision_context, args.min_headroom_mib,
        )
        report["candidates"].append(row)
        write_json(args.output, report)
        if "images_per_second" in row:
            print(f"Batch {size}: {row['images_per_second']:.1f} img/s, "
                  f"{row['peak_reserved_mib']:.0f} MiB peak reserved, {row['status']}", flush=True)
        else:
            print(f"Batch {size}: {row['status']} on {row['failed_trial']} weights", flush=True)

    valid = [candidate for candidate in report["candidates"] if candidate["status"] == "ok"]
    if not valid:
        report["status"] = "failed"
        write_json(args.output, report)
        raise SystemExit("The sweep found no stable batch with enough GPU memory headroom.")
    best = max(valid, key=lambda row: row["images_per_second"])
    report.update(status="complete", selected_batch_size=best["batch_size"])
    write_json(args.output, report)
    print(f"Selected batch {best['batch_size']} at {best['images_per_second']:.1f} images/s", flush=True)


if __name__ == "__main__":
    main()
