"""Check the Ark training path on a few real ImageNet validation images."""

import argparse
import json
import math

import torch

from ark_vision.config import read_config
from ark_vision.workflow import (
    build_backbone,
    build_task,
    device_and_precision,
    router_objective,
    seed_everything,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = read_config("configs/a10/imagenet.toml")
    cfg.training.batch_size = 4
    cfg.data.workers = 0
    precision = "fp32" if args.device == "cpu" else cfg.training.precision
    device, precision_context = device_and_precision(args.device, precision)
    seed_everything(cfg.training.seed)
    backbone = build_backbone(cfg).to(device)
    task = build_task(cfg, backbone)
    batch = next(iter(task.validation_loader(max_examples=4)))
    print("Readiness batch 1/3: loaded 4 ImageNet validation images", flush=True)

    backbone.collect_routing = True
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=cfg.training.lr)
    with precision_context():
        loss = task.train_batch(batch, device)
    router = router_objective(backbone, cfg.model, loss)
    objective = loss + router[0]
    objective.backward()
    routing_grad = backbone.blocks[0].attention.router.weight.grad
    if not math.isfinite(objective.item()) or routing_grad is None:
        raise RuntimeError("The readiness batch did not produce a finite router training objective.")
    if not torch.isfinite(routing_grad).all() or not torch.count_nonzero(routing_grad):
        raise RuntimeError("The readiness batch did not produce finite nonzero router gradients.")
    optimizer.step()
    print("Readiness batch 2/3: backward pass and optimizer update passed", flush=True)

    backbone.eval()
    backbone.collect_routing = False
    with torch.inference_mode(), precision_context():
        result = backbone(batch[0].to(device))
    if result.shape != (4, cfg.data.num_classes) or not torch.isfinite(result).all():
        raise RuntimeError("The readiness batch did not produce finite ImageNet logits.")
    print("Readiness batch 3/3: validation forward passed", flush=True)
    print(json.dumps({"device": str(device), "loss": loss.item(), "router_loss": router[0].item()}), flush=True)


if __name__ == "__main__":
    main()
