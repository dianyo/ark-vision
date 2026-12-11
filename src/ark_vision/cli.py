"""CLI for remote training, validation, and backbone comparisons."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import torch

from .ark import ArkVision
from .benchmark import measure_inference, write_comparison
from .config import experiment_from_dict, read_config
from .workflow import (
    build_backbone,
    build_task,
    device_and_precision,
    git_commit,
    metadata,
    read_checkpoint,
    run_name,
    seed_everything,
    train,
    write_json,
)


def experiment_args(parser):
    parser.add_argument("--backbone", choices=("ark", "convnext", "vit", "swin", "vmamba", "vim"))
    parser.add_argument("--size", choices=("tiny", "small", "base"))
    parser.add_argument("--router", choices=("learned", "learned_topk", "random", "linear", "softmax"))
    parser.add_argument("--exact-ratio", type=float)
    parser.add_argument("--data-root")
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path)


def config_overrides(cfg, args, checkpoint=None):
    if checkpoint is not None and any(
        getattr(args, key) is not None for key in ("backbone", "size", "router", "exact_ratio", "seed")
    ):
        raise ValueError("Backbone, size, routing and seed come from the checkpoint.")
    fields = [
        (cfg.model, "family", "backbone"),
        (cfg.model, "size", "size"),
        (cfg.model, "router", "router"),
        (cfg.model, "exact_ratio", "exact_ratio"),
        (cfg.data, "root", "data_root"),
        (cfg.data, "image_size", "image_size"),
        (cfg.training, "batch_size", "batch_size"),
        (cfg.training, "seed", "seed"),
        (cfg.training, "precision", "precision"),
        (cfg.training, "epochs", "epochs"),
        (cfg.training, "schedule_epochs", "schedule_epochs"),
        (cfg.training, "accumulation", "accumulation"),
    ]
    for obj, field, flag in fields:
        value = getattr(args, flag, None)
        if value is not None:
            setattr(obj, field, value)
    if args.output_dir is not None:
        cfg.output_dir = str(args.output_dir)
    cfg.validate()
    return cfg


def build_for_inference(args):
    checkpoint = read_checkpoint(args.checkpoint) if args.checkpoint else None
    base = experiment_from_dict(checkpoint["config"]) if checkpoint else read_config(args.config)
    cfg = config_overrides(base, args, checkpoint)
    if args.pretrained and (checkpoint is not None or cfg.task != "classification"):
        raise ValueError("--pretrained requires a classification config and a published external backbone.")
    if args.command == "evaluate" or getattr(args, "real_inputs", False):
        cfg.data.root = str(cfg.data_root().resolve())
    device, precision_context = device_and_precision(args.device, cfg.training.precision)
    seed_everything(cfg.training.seed)
    backbone = build_backbone(cfg, pretrained=args.pretrained)
    task = build_task(cfg, backbone)
    task.model.to(device).eval()
    if checkpoint:
        task.model.load_state_dict(checkpoint["model"])
        if cfg.task == "classification":
            task.class_to_idx = checkpoint["class_to_idx"]
        run_id = checkpoint["run_id"]
        commit = checkpoint["commit"]
        if args.output_dir:
            output = args.output_dir / run_id
        else:
            output = args.checkpoint.resolve().parent
    else:
        run_id = run_name(cfg)
        commit = git_commit()
        output = Path(cfg.output_dir) / run_id
        write_json(output / "config.json", cfg.as_dict())
    record = metadata(cfg, task.model, device, run_id, commit)
    record.update(
        checkpoint=args.checkpoint.name if checkpoint else None,
        pretrained_source=getattr(backbone, "pretrained_source", None),
        weights_epoch=checkpoint["epoch"] if checkpoint else None,
        init_run=checkpoint["init_run"] if checkpoint else None,
        backbone_params=sum(p.numel() for p in backbone.parameters()),
        evaluation_commit=git_commit(),
    )
    return cfg, task, backbone, device, precision_context, output, record


def evaluate(args):
    cfg, task, _, device, precision_context, output, record = build_for_inference(args)
    if args.max_examples is not None:
        if cfg.task != "classification" or args.max_examples < 1:
            raise ValueError("--max-examples requires classification and a positive example count.")
        loader = task.validation_loader(max_examples=args.max_examples)
    else:
        loader = task.validation_loader()
    metrics = task.evaluate(loader, device, precision_context)
    record.update(
        {f"val_{key}": value for key, value in metrics.items()},
        batch_size=cfg.training.batch_size,
        validation_examples=len(loader.dataset),
        metric_source="readiness_subset" if args.max_examples is not None else "evaluation",
    )
    path = output / f"evaluation-{uuid4().hex[:8]}.json"
    write_json(path, record)
    print(json.dumps(metrics, indent=2))
    print(path)


def benchmark(args):
    cfg, task, backbone, device, precision_context, output, record = build_for_inference(args)
    make_inputs = task.benchmark_inputs
    if args.real_inputs:
        dataset = task.validation_loader().dataset

        def make_inputs(batch_size, image_size, device):
            images = [dataset[i * len(dataset) // batch_size][0] for i in range(batch_size)]
            if cfg.task == "detection":
                return [image.to(device) for image in images]
            return torch.stack(images).to(device)

    observe = None
    if isinstance(backbone, ArkVision):
        def observe(inputs):
            backbone.collect_routing = True
            try:
                task.predict(inputs)
                stats = backbone.take_routing_stats()
            finally:
                backbone.collect_routing = False
            if stats:
                retained = torch.stack([layer.retained_fraction for layer in stats]).mean().item()
            else:
                retained = float(cfg.model.router == "softmax")
            return {"inference_exact_fraction": retained}

    record["input_kind"] = "validation_images" if args.real_inputs else "synthetic"
    record["measurements"] = measure_inference(
        task.predict, make_inputs, device=device, image_size=cfg.data.image_size,
        batch_sizes=args.batch_sizes, warmup=args.warmup, iterations=args.iterations,
        precision=cfg.training.precision, precision_context=precision_context, observe=observe,
    )
    path = output / f"benchmark-{uuid4().hex[:8]}.json"
    write_json(path, record)
    print(json.dumps(record["measurements"], indent=2))
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train", help="Train one experiment and save best/last checkpoints.")
    experiment_args(training)
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--epochs", type=int)
    training.add_argument("--schedule-epochs", type=int,
                          help="Length of the original warmup and cosine schedule. Later epochs hold min_lr.")
    training.add_argument("--accumulation", type=int)
    start_weights = training.add_mutually_exclusive_group()
    start_weights.add_argument("--init-from", type=Path, help="Initialize a dense run from a classification checkpoint.")
    start_weights.add_argument("--resume", type=Path, help="Resume last.pt, keeping the original learning-rate schedule.")

    evaluation = sub.add_parser("evaluate", help="Evaluate a model on its validation split.")
    timing = sub.add_parser("benchmark", help="Measure warmed inference for one or more batch sizes.")
    for command in (evaluation, timing):
        experiment_args(command)
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--checkpoint", type=Path)
        source.add_argument("--config", type=Path, help="Build a model using this config.")
        command.add_argument("--pretrained", action="store_true", help="Load published ImageNet weights.")
    evaluation.add_argument("--max-examples", type=int, help="Use an evenly sampled validation subset.")
    timing.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8])
    timing.add_argument("--warmup", type=int, default=20)
    timing.add_argument("--iterations", type=int, default=100)
    timing.add_argument("--real-inputs", action="store_true", help="Time resident images from the validation dataset.")

    comparison = sub.add_parser("compare", help="Export quality and benchmark records from multiple runs.")
    comparison.add_argument("--runs-dir", type=Path, default=Path("runs"))
    comparison.add_argument("--output", type=Path, default=Path("runs/comparison.csv"))

    args = parser.parse_args()
    try:
        if args.command == "train":
            cfg = config_overrides(read_config(args.config), args)
            if args.init_from and cfg.task == "classification":
                raise ValueError("--init-from is for transferring a classifier backbone to a dense task.")
            train(cfg, args.device, args.init_from, args.resume)
        elif args.command == "evaluate":
            evaluate(args)
        elif args.command == "benchmark":
            benchmark(args)
        else:
            count = write_comparison(args.runs_dir, args.output)
            print(f"Wrote {count} rows to {args.output}")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
