"""Single-device training, checkpointing, and TensorBoard logging."""

from contextlib import nullcontext
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import subprocess
from time import perf_counter
from uuid import uuid4

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from .ark import ArkVision
from .config import experiment_from_dict


MIB = 2**20


def build_backbone(cfg, *, pretrained=False):
    if cfg.model.family == "ark":
        if pretrained:
            raise ValueError("Published checkpoints are available for external backbones only.")
        return ArkVision(cfg.model, cfg.data.image_size, cfg.data.num_classes)
    from .baselines import build_baseline

    return build_baseline(
        cfg.model.family, cfg.model.size, cfg.data.image_size, cfg.data.num_classes, pretrained=pretrained,
    )


def build_task(cfg, backbone):
    if cfg.task == "classification":
        from .classification import Classification

        return Classification(cfg, backbone)

    from .dense import build_dense_task

    backbone.remove_classifier()
    return build_dense_task(cfg, backbone)


def device_and_precision(device_name, precision):
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the remote PyTorch and NVIDIA driver installation.")
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
        device = torch.device("cuda", torch.cuda.current_device())
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 requires a compatible GPU; set --precision fp16 or fp32.")
    elif device.type != "cpu" or precision != "fp32":
        raise ValueError("Use CUDA or pass --device cpu --precision fp32.")
    if precision == "fp32":
        return device, nullcontext
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return device, lambda: torch.autocast(device_type=device.type, dtype=dtype)


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_name(cfg):
    label = f"{cfg.task}-{cfg.model.family}-{cfg.model.size}"
    if cfg.model.family == "ark":
        label += f"-{cfg.model.router}"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{label}-s{cfg.training.seed}-{timestamp}-{uuid4().hex[:6]}"


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def write_json(path, payload):
    atomic_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def save_checkpoint(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def git_commit():
    try:
        result = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def metadata(cfg, model, device, run_id, commit):
    return {
        "run_id": run_id,
        "task": cfg.task,
        "backbone": cfg.model.family,
        "size": cfg.model.size,
        "seed": cfg.training.seed,
        "router": cfg.model.router if cfg.model.family == "ark" else None,
        "target_exact_ratio": (
            cfg.model.exact_ratio
            if cfg.model.family == "ark" and cfg.model.router in {"learned", "learned_topk", "random"}
            else None
        ),
        "params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "image_size": cfg.data.image_size,
        "precision": cfg.training.precision,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "commit": commit,
    }


def initialize_backbone(backbone, cfg, source_path):
    checkpoint = read_checkpoint(source_path)
    source = experiment_from_dict(checkpoint["config"])
    if source.task != "classification":
        raise ValueError("--init-from expects an Ark-Vision classification checkpoint.")
    if cfg.model != source.model or cfg.data.num_classes != source.data.num_classes:
        raise ValueError("--init-from requires the same backbone, model settings and classification class count.")
    backbone.load_state_dict(checkpoint["model"])
    return checkpoint["run_id"]


def set_learning_rate(optimizer, cfg, step, total_updates, warmup_updates):
    if step >= total_updates:
        lr = cfg.min_lr
    elif step < warmup_updates:
        lr = cfg.lr * (step + 1) / warmup_updates
    else:
        progress = (step - warmup_updates) / max(1, total_updates - warmup_updates - 1)
        lr = cfg.min_lr + (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress)) / 2
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def build_optimizer(model, cfg):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (param.ndim <= 1 or getattr(param, "_no_weight_decay", False)
                or name.rsplit(".", 1)[-1] in {"position", "pos_embed", "cls_token", "relative_position_bias_table"}):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, weight_decay=cfg.weight_decay,
    )


def router_objective(backbone, cfg, task_loss):
    if not isinstance(backbone, ArkVision):
        return task_loss.new_zeros(4)
    routing = backbone.take_routing_stats()
    if not routing:
        # Endpoints route every key to a single memory.
        return task_loss.new_tensor([0, 0, 0, float(cfg.router == "softmax")])
    retained = torch.stack([layer.retained_fraction for layer in routing]).mean()
    if cfg.router == "random":
        return torch.stack((retained * 0, retained * 0, retained * 0, retained))

    approximation = torch.stack([layer.approximation_loss for layer in routing]).mean()
    budget = approximation.new_zeros(())
    if cfg.router == "learned":
        retained_per_image = torch.stack([layer.budget_fraction for layer in routing]).mean(dim=0)
        budget = (retained_per_image - cfg.exact_ratio).relu().square().mean()
    auxiliary = cfg.approximation_weight * approximation + backbone.budget_weight * budget
    return torch.stack((auxiliary, approximation.detach(), budget.detach(), retained))


@torch.no_grad()
def update_router_budget(backbone, model_cfg, retained):
    if model_cfg.family == "ark" and model_cfg.router == "learned":
        error = retained - model_cfg.exact_ratio
        backbone.budget_error_ema.lerp_(error, 0.1)
        backbone.budget_weight.add_(model_cfg.budget_rate * backbone.budget_error_ema)
        backbone.budget_weight.clamp_(0, model_cfg.budget_max)


def train_epoch(task, backbone, loader, optimizer, scaler, cfg, device, precision_context,
                writer, clock, epoch):
    opts = cfg.training
    task.model.train()
    if isinstance(backbone, ArkVision):
        backbone.collect_routing = True
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    examples = 0
    group_examples = 0
    totals = torch.zeros(5, device=device)
    interval = torch.zeros_like(totals)
    interval_examples = 0
    group_retained = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        offset = batch_index % opts.accumulation
        if offset == 0:
            lr = set_learning_rate(
                optimizer, opts, clock["step"], clock["total_updates"], clock["warmup_updates"])
            group_size = min(opts.accumulation, len(loader) - batch_index)
            expected_examples = min(group_size * loader.batch_size, len(loader.dataset) - examples)
        num_examples = len(batch[0])
        with precision_context():
            task_loss = task.train_batch(batch, device)
        router = router_objective(backbone, cfg.model, task_loss)
        scaler.scale((task_loss + router[0]) * (num_examples / expected_examples)).backward()
        values = torch.cat((task_loss.detach().float().reshape(1), router.detach().float()))
        totals += num_examples * values
        interval += num_examples * values
        group_retained += num_examples * values[-1]
        examples += num_examples
        interval_examples += num_examples
        group_examples += num_examples
        if offset + 1 < group_size:
            continue
        if opts.grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(task.model.parameters(), opts.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        update_router_budget(backbone, cfg.model, group_retained / group_examples)
        group_retained.zero_()
        group_examples = 0
        clock["step"] += 1
        if (batch_index + 1 == group_size or clock["step"] % opts.log_every == 0
                or batch_index + 1 == len(loader)):
            values = (interval / interval_examples).tolist()
            writer.add_scalar("train/step_loss", values[0], clock["step"])
            writer.add_scalar("train/learning_rate", lr, clock["step"])
            if cfg.model.family == "ark":
                writer.add_scalar("router/step_exact_fraction", values[-1], clock["step"])
            rate = examples / max(1e-6, perf_counter() - started)
            print(
                f"Train epoch {epoch}/{opts.epochs} batch {batch_index + 1}/{len(loader)} "
                f"loss={values[0]:.4f} lr={lr:.3g} images/s={rate:.1f}", flush=True,
            )
            interval.zero_()
            interval_examples = 0

    if isinstance(backbone, ArkVision):
        backbone.collect_routing = False
    memory = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        memory = torch.cuda.max_memory_allocated(device) / MIB
    seconds = perf_counter() - started
    loss, auxiliary, approx, budget, retained = (totals / examples).tolist()
    if not math.isfinite(loss + auxiliary):
        raise FloatingPointError("Training loss is non-finite. Inspect the previous checkpoint and precision.")
    metrics = {"train_loss": loss, "train_images_per_second": examples / seconds}
    if memory is not None:
        metrics["train_peak_allocated_mib"] = memory
    if cfg.model.family == "ark":
        metrics.update(
            router_loss=auxiliary, router_approximation=approx, router_budget=budget,
            router_exact_fraction=retained, router_budget_weight=backbone.budget_weight.item(),
        )
    return metrics


def check_resume_config(cfg, checkpoint):
    """Return the completed epoch to preserve when extending a finished run."""
    saved = experiment_from_dict(checkpoint["config"])
    saved.data.root = cfg.data.root
    if saved == cfg:
        return None
    original_epochs = saved.training.epochs
    if checkpoint["epoch"] == original_epochs and cfg.training.epochs > original_epochs:
        saved.training.schedule_epochs = saved.training.schedule_epochs or original_epochs
        saved.training.epochs = cfg.training.epochs
        if saved == cfg:
            return original_epochs
    raise ValueError(
        "Resume requires the original settings except for the dataset mount. To extend a finished run, "
        "increase --epochs and set --schedule-epochs to the original schedule length."
    )


def train(cfg, device_name, init_from=None, resume=None):
    cfg.validate()
    cfg.data.root = str(cfg.data_root().resolve())
    device, precision_context = device_and_precision(device_name, cfg.training.precision)
    seed_everything(cfg.training.seed)
    backbone = build_backbone(cfg)
    init_run = initialize_backbone(backbone, cfg, init_from) if init_from else None
    task = build_task(cfg, backbone)
    task.model.to(device)
    optimizer = build_optimizer(task.model, cfg.training)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.training.precision == "fp16")
    checkpoint = read_checkpoint(resume) if resume else None

    extension = None
    extension_commit = None
    if checkpoint is not None:
        extension = check_resume_config(cfg, checkpoint)
        run_id = checkpoint["run_id"]
        run_dir = Path(resume).resolve().parent
        if Path(resume).resolve() != run_dir / "last.pt":
            raise ValueError("Resume requires the run's last.pt checkpoint.")
        task.model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        if cfg.task == "classification":
            task.class_to_idx = checkpoint["class_to_idx"]
        history = checkpoint["history"]
        first_epoch = checkpoint["epoch"] + 1
        step = checkpoint["step"]
        init_run = checkpoint["init_run"]
        init_from = checkpoint["init_from"]
        commit = checkpoint["commit"]
        extension_commit = git_commit() if extension is not None else checkpoint.get("extension_commit")
    else:
        run_id = run_name(cfg)
        run_dir = Path(cfg.output_dir) / run_id
        history = []
        first_epoch = 1
        step = 0
        commit = git_commit()

    train_loader, val_loader = task.loaders()
    if len(train_loader) == 0:
        raise ValueError("The training split is empty.")
    updates_per_epoch = math.ceil(len(train_loader) / cfg.training.accumulation)
    schedule_epochs = cfg.training.schedule_epochs or cfg.training.epochs
    if checkpoint is not None:
        if step != checkpoint["epoch"] * updates_per_epoch:
            raise ValueError("The number of updates per epoch differs from the checkpoint.")
        if extension is not None:
            milestone = run_dir / f"epoch-{extension}.pt"
            if not milestone.exists():
                save_checkpoint(milestone, checkpoint)
            print(f"Preserved {milestone}. Continuing at min_lr={cfg.training.min_lr:g}.", flush=True)
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        del checkpoint
    clock = {
        "step": step,
        "total_updates": schedule_epochs * updates_per_epoch,
        "warmup_updates": min(cfg.training.warmup_epochs, schedule_epochs - 1) * updates_per_epoch,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", cfg.as_dict())
    print(f"Run directory: {run_dir}", flush=True)
    common = metadata(cfg, task.model, device, run_id, commit)
    common.update(
        batch_size=cfg.training.batch_size, accumulation=cfg.training.accumulation,
        schedule_epochs=schedule_epochs, target_epochs=cfg.training.epochs,
        extension_commit=extension_commit,
        init_from=str(init_from) if init_from else None, init_run=init_run,
        validation_examples=len(val_loader.dataset),
        backbone_params=sum(p.numel() for p in backbone.parameters()),
    )
    if first_epoch > cfg.training.epochs:
        write_history(run_dir, common, history, task.quality_metric)
        print(f"Run already completed at epoch {first_epoch - 1}.", flush=True)
        return
    with SummaryWriter(str(run_dir), purge_step=step + 1 if resume else None) as writer:
        writer.add_text("config", "\x60\x60\x60json\n" + json.dumps(cfg.as_dict(), indent=2) + "\n\x60\x60\x60", step)
        for epoch in range(first_epoch, cfg.training.epochs + 1):
            train_metrics = train_epoch(
                task, backbone, train_loader, optimizer, scaler, cfg, device, precision_context,
                writer, clock, epoch,
            )
            quality = task.evaluate(val_loader, device, precision_context)
            record = {"epoch": epoch, **train_metrics, **{f"val_{key}": value for key, value in quality.items()}}
            history.append(record)
            for key, value in train_metrics.items():
                group, metric = key.split("_", 1)
                writer.add_scalar(f"{group}/{metric}", value, clock["step"])
            for key, value in quality.items():
                writer.add_scalar(f"val/{key}", value, clock["step"])
            writer.add_scalar("progress/epoch", epoch, clock["step"])
            writer.flush()
            payload = {
                "run_id": run_id, "config": cfg.as_dict(), "commit": commit, "extension_commit": extension_commit,
                "epoch": epoch, "step": clock["step"], "history": history,
                "model": task.model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "init_run": init_run, "init_from": str(init_from) if init_from else None,
                "class_to_idx": getattr(task, "class_to_idx", None),
                "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            if best_epoch(history, task.quality_metric) == epoch:
                save_checkpoint(run_dir / "best.pt", payload)
            save_checkpoint(run_dir / "last.pt", payload)
            write_history(run_dir, common, history, task.quality_metric)
            print(json.dumps(record), flush=True)


def best_epoch(history, metric):
    return max(history, key=lambda row: row[f"val_{metric}"])["epoch"]


def write_history(run_dir, common, history, metric):
    atomic_text(run_dir / "history.jsonl", "".join(json.dumps(row) + "\n" for row in history))
    best = history[best_epoch(history, metric) - 1]
    summary = {
        **common, **best, "epochs_completed": len(history), "checkpoint": "best.pt",
        "weights_epoch": best["epoch"], "metric_source": "training_validation",
    }
    peaks = [row["train_peak_allocated_mib"] for row in history if "train_peak_allocated_mib" in row]
    if peaks:
        summary["train_peak_allocated_mib"] = max(peaks)
    write_json(run_dir / "summary.json", summary)
