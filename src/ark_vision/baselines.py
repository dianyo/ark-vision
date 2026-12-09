"""Published backbone families behind a common spatial-feature interface."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import math
import os
import sys
from functools import cache
from pathlib import Path
from types import ModuleType
from urllib.parse import urlsplit

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F


_TIMM_MODELS = {
    "convnext": "convnext_{size}",
    "vit": "vit_{size}_patch16_224",
    "swin": "swin_{size}_patch4_window7_224",
}
_TIMM_PRETRAINED_MODELS = {
    "convnext": "convnext_{size}.fb_in1k",
    # DeiT uses the ViT architecture and has published ImageNet-1K-only weights at all three sizes.
    "vit": "deit_{size}_patch16_224.fb_in1k",
    "swin": "swin_{size}_patch4_window7_224.ms_in1k",
}
_VMAMBA_MODELS = {
    "tiny": "vmamba_tiny_s1l8",
    "small": "vmamba_small_s1l20",
    "base": "vmamba_base_s1l20",
}
_VMAMBA_RELEASE = "https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/"
_VMAMBA_WEIGHTS = {
    "tiny": "vssm1_tiny_0230s_ckpt_epoch_264.pth",
    "small": "vssm1_small_0229s_ckpt_epoch_240.pth",
    "base": "vssm1_base_0229s_ckpt_epoch_225.pth",
}
_VIM_WIDTHS = {"tiny": 192, "small": 384, "base": 768}
_VIM_WEIGHTS = {
    "tiny": (
        "757b3e9ff444134ea9a44dcf4c61a252d4758807",
        "vim_t_midclstok_76p1acc.pth",
        "fedb1e60267f3bc7b2a8443f2ddead8d39e019d10247a87252162b3789801fd5",
    ),
    "small": (
        "44c393461368b766fdc822619d0ad8af7dc887fa",
        "vim_s_midclstok_80p5acc.pth",
        "aae4583e2def6389b66cfaf292cfade47a873182a39adbec19ec55b730ea9fe3",
    ),
    "base": (
        "7eb144c8b1eb2cfc1ebf26c3b95b540476e49a41",
        "vim_b_midclstok_81p9acc.pth",
        "647fbc0cd50187bf26e5c2e0a5c94b91523de3ff4ffe4337a0178c3421e08881",
    ),
}


def _load_pinned_vim_weights(url: str, sha256: str):
    cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / Path(urlsplit(url).path).name
    if not path.is_file():
        torch.hub.download_url_to_file(url, str(path), hash_prefix=sha256)
    with path.open("rb") as checkpoint:
        if hashlib.file_digest(checkpoint, "sha256").hexdigest() != sha256:
            raise ValueError(f"Published ViM checkpoint checksum mismatch: {path}")
        checkpoint.seek(0)
        # The author's pinned archive includes argparse.Namespace alongside its model tensors.
        return torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]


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
        self.pretrained_source: str | None = None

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
    def __init__(self, family: str, size: str, image_size: int, num_classes: int, pretrained: bool):
        kwargs = {"img_size": image_size} if family in ("vit", "swin") else {}
        model_name = (_TIMM_PRETRAINED_MODELS if pretrained else _TIMM_MODELS)[family].format(size=size)
        model = timm.create_model(
            model_name, pretrained=pretrained, num_classes=num_classes, **kwargs
        )
        super().__init__(model, (model.num_features,))
        self.family = family
        if pretrained:
            self.pretrained_source = f"https://huggingface.co/timm/{model_name}"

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
    def __init__(self, size: str, num_classes: int, pretrained: bool):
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
        if pretrained:
            self.pretrained_source = _VMAMBA_RELEASE + _VMAMBA_WEIGHTS[size]
            checkpoint = torch.hub.load_state_dict_from_url(
                self.pretrained_source, map_location="cpu", weights_only=True
            )
            self.model.load_state_dict(checkpoint["model"])

    def forward_features(self, images: Tensor) -> tuple[Tensor, ...]:
        x = self.model.patch_embed(images)
        for stage in self.model.layers:
            x = stage(x)
        return (self.model.classifier.norm(x),)

    def remove_classifier(self) -> None:
        self.model.classifier.head = nn.Identity()


class _ViMBaseline(_Baseline):
    def __init__(self, size: str, image_size: int, num_classes: int, pretrained: bool):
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
        if pretrained:
            revision, filename, sha256 = _VIM_WEIGHTS[size]
            self.pretrained_source = f"https://huggingface.co/hustvl/Vim-{size}-midclstok/resolve/{revision}/{filename}"
            state = _load_pinned_vim_weights(self.pretrained_source, sha256)
            _resize_absolute_position(state, "pos_embed", self.model.pos_embed, middle_token=True)
            self.model.load_state_dict(state)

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


def build_baseline(family: str, size: str, image_size: int, num_classes: int, pretrained: bool = False) -> nn.Module:
    """Build a baseline with native classification and a tuple of NCHW spatial maps."""
    if size not in _VIM_WIDTHS:
        raise ValueError(f"Unsupported backbone size {size!r}. Choose tiny, small, or base.")
    if image_size < 32 or (family == "swin" and image_size % 32) or (family in {"vit", "vim"} and image_size % 16):
        raise ValueError("Image size must be at least 32 and a multiple of 32 for Swin or 16 for ViT/ViM.")
    if num_classes < 0:
        raise ValueError("Number of classes cannot be negative.")
    if pretrained and num_classes != 1000:
        raise ValueError("Published ImageNet-1K weights require the original 1000-class classifier.")
    if family in _TIMM_MODELS:
        return _TimmBaseline(family, size, image_size, num_classes, pretrained)
    if family == "vmamba":
        return _VMambaBaseline(size, num_classes, pretrained)
    if family == "vim":
        return _ViMBaseline(size, image_size, num_classes, pretrained)
    raise ValueError(f"Unknown baseline family {family!r}.")
