"""Published backbone families behind a common spatial-feature interface."""

from __future__ import annotations

import importlib.util
import inspect
import math
import os
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F


_TIMM_MODELS = {
    "convnext": "convnext_{size}",
    "vit": "vit_{size}_patch16_224",
    "swin": "swin_{size}_patch4_window7_224",
}
_VMAMBA_MODELS = {
    "tiny": "vmamba_tiny_s1l8",
    "small": "vmamba_small_s1l20",
    "base": "vmamba_base_s1l20",
}
_VIM_WIDTHS = {"tiny": 192, "small": 384, "base": 768}


def _checkout_file(variable: str, relative_file: str) -> Path:
    if not (checkout := os.environ.get(variable)):
        raise RuntimeError(f"Set {variable} to the upstream checkout root. See the README for setup.")
    source = Path(checkout).expanduser().resolve() / relative_file
    if not source.is_file():
        raise RuntimeError(f"Expected {source}. Check the checkout in {variable}.")
    return source


@cache
def _load_upstream(source: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load the upstream model at {source}.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # Required by timm's registration decorators.
    sys.path.insert(0, str(source.parent))  # ViM imports its sibling rope.py.
    try:
        spec.loader.exec_module(module)
    except (ImportError, OSError) as error:
        sys.modules.pop(module_name, None)
        raise RuntimeError(f"Could not import {source}. See the upstream setup in the README.") from error
    finally:
        sys.path.remove(str(source.parent))
    return module


def _resize_absolute_position(state, key: str, target: Tensor, middle_token: bool) -> None:
    """Resize a square patch grid without changing the class-token position vector."""
    source = state.get(key)
    if source is None or source.shape == target.shape:
        return
    if source.ndim != 3 or source.shape[0] != 1 or source.shape[2] != target.shape[2]:
        return  # Let PyTorch report incompatible weights.

    old_tokens, new_tokens = source.shape[1] - 1, target.shape[1] - 1
    if old_tokens < 1:
        return
    old_side, new_side = math.isqrt(old_tokens), math.isqrt(new_tokens)
    if old_side * old_side != old_tokens or new_side * new_side != new_tokens:
        return

    old_index = old_tokens // 2 if middle_token else 0
    new_index = new_tokens // 2 if middle_token else 0
    cls_position = source[:, old_index : old_index + 1]
    positions = torch.cat((source[:, :old_index], source[:, old_index + 1 :]), dim=1)
    positions = positions.transpose(1, 2).reshape(1, -1, old_side, old_side)
    positions = F.interpolate(positions.float(), (new_side, new_side), mode="bicubic", align_corners=False)
    positions = positions.flatten(2).transpose(1, 2).to(source.dtype)
    state[key] = torch.cat((positions[:, :new_index], cls_position, positions[:, new_index:]), dim=1)


class _Baseline(nn.Module):
    def __init__(self, model: nn.Module, feature_channels: tuple[int, ...]):
        super().__init__()
        self.model = model
        self.feature_channels = feature_channels

    def forward(self, images: Tensor) -> Tensor:
        return self.model(images)

    def remove_classifier(self) -> None:
        """Drop classification-only parameters once a dense task has loaded initial weights."""
        self.model.head = nn.Identity()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        self._resize_checkpoint_positions(state_dict, prefix + "model.")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _resize_checkpoint_positions(self, state, prefix: str) -> None:
        pass


class _TimmBaseline(_Baseline):
    def __init__(self, family: str, size: str, image_size: int, num_classes: int):
        kwargs = {"img_size": image_size} if family in ("vit", "swin") else {}
        model = timm.create_model(
            _TIMM_MODELS[family].format(size=size), pretrained=False, num_classes=num_classes, **kwargs
        )
        super().__init__(model, (model.num_features,))
        self.family = family

    def forward_features(self, images: Tensor) -> tuple[Tensor, ...]:
        maps = self.model.forward_intermediates(images, indices=(-1,), norm=True, intermediates_only=True)
        return tuple(maps)

    def _resize_checkpoint_positions(self, state, prefix: str) -> None:
        if self.family == "vit":
            _resize_absolute_position(state, prefix + "pos_embed", self.model.pos_embed, middle_token=False)
        elif self.family == "swin":
            for name, param in self.model.named_parameters():
                if not name.endswith("relative_position_bias_table"):
                    continue
                key = prefix + name
                source = state.get(key)
                if source is None or source.shape == param.shape or source.ndim != 2:
                    continue
                old_side = math.isqrt(source.shape[0])
                new_side = math.isqrt(param.shape[0])
                if old_side**2 != source.shape[0] or new_side**2 != param.shape[0] or source.shape[1] != param.shape[1]:
                    continue
                table = source.T.reshape(1, -1, old_side, old_side)
                table = F.interpolate(table.float(), (new_side, new_side), mode="bicubic", align_corners=False)
                state[key] = table.flatten(2)[0].T.to(source.dtype)


class _VMambaBaseline(_Baseline):
    def __init__(self, size: str, num_classes: int):
        source = _checkout_file("ARK_VMAMBA_ROOT", "vmamba.py")
        upstream = _load_upstream(source, "ark_vision._upstream_vmamba")
        if not upstream.WITH_SELECTIVESCAN_MAMBA:
            raise RuntimeError("VMamba requires the compiled selective_scan_cuda extension for comparable timings.")
        model = getattr(upstream, _VMAMBA_MODELS[size])(pretrained=False, channel_first=True)
        if num_classes != 1000:
            model.num_classes = num_classes
            model.classifier.head = nn.Linear(model.num_features, num_classes) if num_classes else nn.Identity()
            model.classifier.head.apply(model._init_weights)
        super().__init__(model, (model.num_features,))

    def forward_features(self, images: Tensor) -> tuple[Tensor, ...]:
        x = self.model.patch_embed(images)
        for stage in self.model.layers:
            x = stage(x)
        return (self.model.classifier.norm(x),)

    def remove_classifier(self) -> None:
        self.model.classifier.head = nn.Identity()


class _ViMBaseline(_Baseline):
    def __init__(self, size: str, image_size: int, num_classes: int):
        source = _checkout_file("ARK_VIM_ROOT", "vim/models_mamba.py")
        upstream = _load_upstream(source, "ark_vision._upstream_vim")
        if "bimamba_type" not in inspect.signature(upstream.Mamba).parameters or upstream.rms_norm_fn is None:
            raise RuntimeError("ViM requires the bidirectional Mamba and Triton kernels from its upstream checkout.")
        try:
            importlib.import_module("causal_conv1d_cuda")
        except (ImportError, OSError) as error:
            raise RuntimeError("ViM requires the causal-conv1d CUDA extension from its upstream checkout.") from error

        model = upstream.VisionMamba(
            img_size=image_size,
            num_classes=num_classes,
            patch_size=16,
            embed_dim=_VIM_WIDTHS[size],
            depth=24,
            rms_norm=True,
            residual_in_fp32=True,
            fused_add_norm=True,
            final_pool_type="mean",
            if_abs_pos_embed=True,
            bimamba_type="v2",
            if_cls_token=True,
            if_divide_out=True,
            use_middle_cls_token=True,
        )
        super().__init__(model, (model.num_features,))
        self.rms_norm = upstream.rms_norm_fn

    def forward_features(self, images: Tensor) -> tuple[Tensor, ...]:
        # The published forward selects the class token after final RMSNorm.
        # Preserve that token in the mixer and only remove it when returning the patch grid.
        tokens = self.model.patch_embed(images)
        batch, patches, channels = tokens.shape
        cls_index = patches // 2
        cls_token = self.model.cls_token.expand(batch, -1, -1)
        tokens = torch.cat((tokens[:, :cls_index], cls_token, tokens[:, cls_index:]), dim=1)
        tokens = self.model.pos_drop(tokens + self.model.pos_embed)
        residual = None
        for block in self.model.layers:
            tokens, residual = block(tokens, residual)
        norm = self.model.norm_f
        tokens = self.rms_norm(
            self.model.drop_path(tokens), norm.weight, norm.bias,
            eps=norm.eps, residual=residual, prenorm=False, residual_in_fp32=True,
        )
        tokens = torch.cat((tokens[:, :cls_index], tokens[:, cls_index + 1 :]), dim=1)
        height, width = self.model.patch_embed.grid_size
        return (tokens.transpose(1, 2).reshape(batch, channels, height, width).contiguous(),)

    def _resize_checkpoint_positions(self, state, prefix: str) -> None:
        _resize_absolute_position(state, prefix + "pos_embed", self.model.pos_embed, middle_token=True)


def build_baseline(family: str, size: str, image_size: int, num_classes: int) -> nn.Module:
    """Build a baseline with native classification and a tuple of NCHW spatial maps."""
    if size not in _VIM_WIDTHS:
        raise ValueError(f"Unsupported backbone size {size!r}. Choose tiny, small, or base.")
    if image_size < 32 or (family == "swin" and image_size % 32) or (family in {"vit", "vim"} and image_size % 16):
        raise ValueError("Image size must be at least 32 and a multiple of 32 for Swin or 16 for ViT/ViM.")
    if num_classes < 0:
        raise ValueError("Number of classes cannot be negative.")
    if family in _TIMM_MODELS:
        return _TimmBaseline(family, size, image_size, num_classes)
    if family == "vmamba":
        return _VMambaBaseline(size, num_classes)
    if family == "vim":
        return _ViMBaseline(size, image_size, num_classes)
    raise ValueError(f"Unknown baseline family {family!r}.")
