"""ImageNet folder loading and classification metrics."""

import math

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Classification:
    quality_metric = "top1"

    def __init__(self, cfg, model):
        self.cfg = cfg
        self.model = model
        self.class_to_idx = None

    def _loader(self, train, max_examples=None):
        size = self.cfg.data.image_size
        interpolation = transforms.InterpolationMode.BICUBIC
        if train:
            crop = [
                transforms.RandomResizedCrop(size, interpolation=interpolation),
                transforms.RandomHorizontalFlip(),
                transforms.RandAugment(interpolation=transforms.InterpolationMode.BILINEAR),
            ]
        else:
            crop = [
                transforms.Resize(math.floor(size / 0.875), interpolation=interpolation),
                transforms.CenterCrop(size),
            ]
        transform = transforms.Compose([*crop, transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        split = "train" if train else "val"
        dataset = ImageFolder(self.cfg.data_root() / split, transform=transform)
        if len(dataset.class_to_idx) != self.cfg.data.num_classes:
            raise ValueError(
                f"{split} has {len(dataset.class_to_idx)} class folders; "
                f"expected {self.cfg.data.num_classes}"
            )
        if self.class_to_idx is not None and self.class_to_idx != dataset.class_to_idx:
            raise ValueError(f"Class indices in {split} differ from the training/checkpoint class map")
        self.class_to_idx = dataset.class_to_idx
        if max_examples is not None and max_examples < len(dataset):
            stride = len(dataset) / max_examples
            indices = [int((index + 0.5) * stride) for index in range(max_examples)]
            dataset = Subset(dataset, indices)
        return DataLoader(
            dataset, batch_size=self.cfg.training.batch_size, shuffle=train,
            num_workers=self.cfg.data.workers, pin_memory=True,
        )

    def loaders(self):
        return self._loader(train=True), self.validation_loader()

    def validation_loader(self, max_examples=None):
        return self._loader(train=False, max_examples=max_examples)

    def train_batch(self, batch, device):
        images, targets = (item.to(device, non_blocking=True) for item in batch)
        return F.cross_entropy(self.model(images), targets, label_smoothing=self.cfg.training.label_smoothing)

    def benchmark_inputs(self, batch_size, image_size, device):
        return torch.randn(batch_size, 3, image_size, image_size, device=device)

    def predict(self, inputs):
        return self.model(inputs)

    @torch.inference_mode()
    def evaluate(self, loader, device, precision_context):
        self.model.eval()
        classes = self.cfg.data.num_classes
        k = min(5, classes)
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros(2, dtype=torch.int64, device=device)
        for batch_index, (images, targets) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with precision_context():
                logits = self.predict(images)
                loss_sum += F.cross_entropy(logits, targets, reduction="sum")
            matches = logits.topk(k, dim=-1).indices.eq(targets.unsqueeze(-1))
            correct[0] += matches[:, 0].sum()
            correct[1] += matches.any(dim=-1).sum()
            if batch_index == 1 or batch_index % 100 == 0 or batch_index == len(loader):
                print(f"Validation batch {batch_index}/{len(loader)}", flush=True)
        count = len(loader.dataset)
        top1, topk = correct.tolist()
        metrics = {"loss": loss_sum.item() / count, "top1": top1 * 100 / count}
        if classes >= 5:
            metrics["top5"] = topk * 100 / count
        return metrics
