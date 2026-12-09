"""COCO box detection and ADE20K semantic segmentation experiments."""

from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CocoDetection
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.models.detection.rpn import RPNHead
from torchvision.ops import MultiScaleRoIAlign, box_convert
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
ADE_CLASSES = 150
ADE_IGNORE = 255
COCO_CLASSES = 80
FEATURE_STRIDE = 16
HEAD_CHANNELS = 128


def _last_feature(backbone: nn.Module, images: Tensor) -> Tensor:
    feature = backbone.forward_features(images)[-1]
    size = (images.shape[-2] // FEATURE_STRIDE, images.shape[-1] // FEATURE_STRIDE)
    if feature.shape[-2:] != size:
        feature = F.interpolate(feature, size=size, mode="bilinear", align_corners=False)
    return feature


def _loader(dataset, cfg, train, collate_fn=None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=train,
        num_workers=cfg.data.workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )


class _CocoBoxes(CocoDetection):
    def __init__(self, root: Path, train: bool):
        split = "train2017" if train else "val2017"
        image_root = root / split
        annotations = root / "annotations" / f"instances_{split}.json"
        if not image_root.is_dir() or not annotations.is_file():
            raise FileNotFoundError(f"COCO requires {image_root} and {annotations}")
        super().__init__(str(image_root), str(annotations))
        self.train = train
        self.category_ids = tuple(sorted(self.coco.getCatIds()))
        if len(self.category_ids) != COCO_CLASSES:
            raise ValueError(f"Expected {COCO_CLASSES} COCO categories in {annotations}")
        self.category_to_label = {
            category_id: label for label, category_id in enumerate(self.category_ids, start=1)
        }

    def __getitem__(self, index):
        image, annotations = super().__getitem__(index)
        width, height = image.size
        boxes, labels = [], []
        for annotation in annotations:
            if annotation.get("iscrowd", 0):
                continue
            x, y, w, h = annotation["bbox"]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(width, x + w), min(height, y + h)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.category_to_label[annotation["category_id"]])

        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.train and torch.rand(()) < 0.5:
            image = TF.hflip(image)
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]

        return TF.to_tensor(image), {
            "boxes": boxes,
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": self.ids[index],
        }


def _collate_boxes(batch):
    return tuple(zip(*batch))


class _DetectorFeatures(nn.Module):
    out_channels = HEAD_CHANNELS

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.projection = nn.Conv2d(backbone.feature_channels[-1], self.out_channels, 1)

    def forward(self, images):
        return self.projection(_last_feature(self.backbone, images)).float()


class _FloatRPNHead(RPNHead):
    def forward(self, features):
        scores, deltas = super().forward(features)
        return [score.float() for score in scores], [delta.float() for delta in deltas]


class _FloatBoxPredictor(FastRCNNPredictor):
    def forward(self, features):
        scores, deltas = super().forward(features)
        return scores.float(), deltas.float()


class _Detection:
    quality_metric = "ap"

    def __init__(self, cfg, backbone):
        self.cfg = cfg
        size = cfg.data.image_size
        anchors = AnchorGenerator(((16, 32, 64, 128, 256, 512),), ((0.5, 1.0, 2.0),))
        pool_size = 7
        box_width = 1024
        # Keep box geometry and logits in FP32 for mixed-precision CUDA NMS,
        # including torchvision 0.16's kernel, which lacks BF16 dispatch.
        self.model = FasterRCNN(
            _DetectorFeatures(backbone),
            num_classes=None,
            min_size=size,
            max_size=size,
            fixed_size=(size, size),
            image_mean=MEAN,
            image_std=STD,
            rpn_anchor_generator=anchors,
            rpn_head=_FloatRPNHead(HEAD_CHANNELS, anchors.num_anchors_per_location()[0]),
            box_roi_pool=MultiScaleRoIAlign(featmap_names=["0"], output_size=pool_size, sampling_ratio=2),
            box_head=TwoMLPHead(HEAD_CHANNELS * pool_size**2, box_width),
            box_predictor=_FloatBoxPredictor(box_width, COCO_CLASSES + 1),
        )

    def loaders(self):
        train = _CocoBoxes(Path(self.cfg.data.root), train=True)
        validation_loader = self.validation_loader()
        if train.category_ids != validation_loader.dataset.category_ids:
            raise ValueError("COCO train and validation category IDs differ")
        return _loader(train, self.cfg, True, _collate_boxes), validation_loader

    def validation_loader(self):
        dataset = _CocoBoxes(Path(self.cfg.data.root), train=False)
        return _loader(dataset, self.cfg, False, _collate_boxes)

    def train_batch(self, batch, device):
        images, targets = batch
        images = [image.to(device, non_blocking=True) for image in images]
        targets = [
            {field: target[field].to(device, non_blocking=True) for field in ("boxes", "labels")}
            for target in targets
        ]
        return sum(self.model(images, targets).values())

    def benchmark_inputs(self, batch_size, image_size, device):
        if image_size != self.cfg.data.image_size:
            raise ValueError("Detection benchmark size must match data.image_size")
        return list(torch.rand(batch_size, 3, image_size, image_size, device=device).unbind(0))

    def predict(self, inputs):
        return self.model(inputs)

    @torch.inference_mode()
    def evaluate(self, loader, device, precision_context):
        from pycocotools.cocoeval import COCOeval

        self.model.eval()
        dataset = loader.dataset
        image_ids, results = [], []
        for images, targets in loader:
            with precision_context():
                predictions = self.predict([image.to(device, non_blocking=True) for image in images])
            for target, prediction in zip(targets, predictions):
                image_id = target["image_id"]
                image_ids.append(image_id)
                boxes = box_convert(prediction["boxes"].float(), in_fmt="xyxy", out_fmt="xywh").tolist()
                labels = prediction["labels"].tolist()
                scores = prediction["scores"].float().tolist()
                results.extend(
                    {"image_id": image_id, "category_id": dataset.category_ids[label - 1], "bbox": box, "score": score}
                    for box, label, score in zip(boxes, labels, scores)
                )

        if not results:
            return {"ap": 0.0, "ap50": 0.0, "ap75": 0.0}
        evaluator = COCOeval(dataset.coco, dataset.coco.loadRes(results), iouType="bbox")
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        return {key: float(value) * 100 for key, value in zip(("ap", "ap50", "ap75"), evaluator.stats[:3])}


class _ADE20K(Dataset):
    def __init__(self, root: Path, image_size: int, train: bool):
        split = "training" if train else "validation"
        self.mask_dir = root / "annotations" / split
        image_dir = root / "images" / split
        self.images = sorted(image_dir.glob("*.jpg"))
        if not self.images or not self.mask_dir.is_dir():
            raise FileNotFoundError(f"ADE20K Scene Parsing requires images in {image_dir} and masks in {self.mask_dir}")
        self.size = [image_size, image_size]
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as image_file:
            image = image_file.convert("RGB")
        with Image.open(self.mask_dir / f"{path.stem}.png") as mask_file:
            mask = TF.resize(mask_file, self.size, interpolation=InterpolationMode.NEAREST)

        image = TF.resize(image, self.size, interpolation=InterpolationMode.BILINEAR)
        if self.train and torch.rand(()) < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)

        labels = TF.pil_to_tensor(mask)
        if labels.size(0) != 1:
            raise ValueError(f"Expected one label-ID channel in ADE20K mask {path.stem}.png")
        labels = labels[0].to(torch.int64)
        labels = torch.where((labels > 0) & (labels <= ADE_CLASSES), labels - 1, ADE_IGNORE)
        return TF.normalize(TF.to_tensor(image), MEAN, STD), labels


class _SemanticModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.decoder = nn.Sequential(
            nn.Conv2d(backbone.feature_channels[-1], HEAD_CHANNELS, 1),
            nn.GroupNorm(8, HEAD_CHANNELS),
            nn.GELU(),
            nn.Conv2d(HEAD_CHANNELS, HEAD_CHANNELS, 3, padding=1),
            nn.GroupNorm(8, HEAD_CHANNELS),
            nn.GELU(),
            nn.Conv2d(HEAD_CHANNELS, ADE_CLASSES, 1),
        )

    def forward(self, images):
        logits = self.decoder(_last_feature(self.backbone, images))
        return F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)


class _Segmentation:
    quality_metric = "miou"

    def __init__(self, cfg, backbone):
        self.cfg = cfg
        self.model = _SemanticModel(backbone)

    def loaders(self):
        dataset = _ADE20K(Path(self.cfg.data.root), self.cfg.data.image_size, train=True)
        return _loader(dataset, self.cfg, True), self.validation_loader()

    def validation_loader(self):
        dataset = _ADE20K(Path(self.cfg.data.root), self.cfg.data.image_size, train=False)
        return _loader(dataset, self.cfg, False)

    def train_batch(self, batch, device):
        images, labels = (item.to(device, non_blocking=True) for item in batch)
        logits = self.model(images)
        loss = F.cross_entropy(logits, labels, ignore_index=ADE_IGNORE, reduction="sum")
        return loss / labels.ne(ADE_IGNORE).sum().clamp_min(1)

    def benchmark_inputs(self, batch_size, image_size, device):
        return torch.randn(batch_size, 3, image_size, image_size, device=device)

    def predict(self, inputs):
        return self.model(inputs).argmax(dim=1)

    @torch.inference_mode()
    def evaluate(self, loader, device, precision_context):
        self.model.eval()
        confusion = torch.zeros(ADE_CLASSES * ADE_CLASSES, device=device, dtype=torch.int64)
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with precision_context():
                predictions = self.predict(images)
            valid = labels.ne(ADE_IGNORE)
            encoded = ADE_CLASSES * labels[valid] + predictions[valid]
            confusion += torch.bincount(encoded, minlength=confusion.numel())

        confusion = confusion.reshape(ADE_CLASSES, ADE_CLASSES).double()
        intersections = confusion.diag()
        unions = confusion.sum(dim=1) + confusion.sum(dim=0) - intersections
        present = unions > 0
        iou = (intersections[present] / unions[present]).sum() / present.sum().clamp_min(1)
        accuracy = intersections.sum() / confusion.sum().clamp_min(1)
        return {"miou": iou.item() * 100, "pixel_accuracy": accuracy.item() * 100}


def build_dense_task(cfg, backbone):
    """Construct a dense task without opening datasets until loaders are requested."""
    if cfg.data.image_size < 32 or cfg.data.image_size % 32:
        raise ValueError("Dense tasks require data.image_size to be a positive multiple of 32")
    if cfg.task == "detection":
        return _Detection(cfg, backbone)
    if cfg.task == "segmentation":
        return _Segmentation(cfg, backbone)
    raise ValueError(f"Unknown dense task: {cfg.task}")
