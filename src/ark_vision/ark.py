from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


SIZES = {"tiny": (192, 12, 3), "small": (384, 12, 6), "base": (768, 12, 12)}
EPS = 1e-8


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        fp32 = x.float()
        normalized = fp32 * (fp32.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
        return (normalized * self.weight).to(x.dtype)


def gather_tokens(x, indices):
    return x.gather(-2, indices.unsqueeze(-1).expand(*indices.shape, x.shape[-1]))


@dataclass
class LayerRouting:
    retained_fraction: torch.Tensor
    approximation_loss: torch.Tensor | None = None
    budget_fraction: torch.Tensor | None = None


class ArkAttention(nn.Module):
    """Each head routes its keys and values; all image queries read both memories."""

    def __init__(self, dim, heads, cfg):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.cfg = cfg
        self.qkv = nn.Linear(dim, 3 * dim)
        if cfg.router != "linear":
            self.query_norm = RMSNorm(self.head_dim)
            self.key_norm = RMSNorm(self.head_dim)
        self.output_norm = RMSNorm(self.head_dim)
        self.gate = nn.Linear(dim, dim)
        self.projection = nn.Linear(dim, dim)
        if cfg.router != "softmax":
            self.linear_query_norm = RMSNorm(self.head_dim)
            self.linear_key_norm = RMSNorm(self.head_dim)
            if cfg.adapter_rank:
                self.adapter = nn.Sequential(
                    nn.Linear(dim, cfg.adapter_rank, bias=False),
                    nn.Linear(cfg.adapter_rank, 2 * dim, bias=False),
                )
                nn.init.zeros_(self.adapter[-1].weight)
        if cfg.router in {"learned", "learned_topk", "random"}:
            self.router = nn.Linear(dim, heads, bias=False)
            nn.init.normal_(self.router.weight, std=0.01)
            if cfg.router == "random":
                # Keep the parameter count matched to learned routing.
                self.router.requires_grad_(False)

    def approximation(self, q, k, q_linear, k_linear, router_logits):
        batch, heads, tokens, _ = q.shape
        indices = torch.randint(tokens, (batch, 1, self.cfg.sampled_queries), device=q.device)
        indices = indices.expand(-1, heads, -1)
        with torch.autocast(device_type=q.device.type, enabled=False):
            q_sample = gather_tokens(q.detach().float(), indices)
            ql_sample = gather_tokens(q_linear.detach(), indices)
            exact_prob = (q_sample @ k.detach().float().transpose(-2, -1)
                          / math.sqrt(self.head_dim)).softmax(dim=-1)
            linear_scores = ql_sample @ k_linear.detach().transpose(-2, -1)
            linear_prob = linear_scores / linear_scores.sum(dim=-1, keepdim=True).clamp_min(EPS)
            prob = router_logits.float().sigmoid().unsqueeze(-2)
            relaxed = prob * exact_prob + (1 - prob) * linear_prob
            relaxed = relaxed / relaxed.sum(dim=-1, keepdim=True).clamp_min(EPS)
            return F.kl_div(relaxed.clamp_min(EPS).log(), exact_prob, reduction="none").sum(-1).mean()

    def linear_memory(self, q_linear, k_linear, v, exact_mask):
        with torch.autocast(device_type=v.device.type, enabled=False):
            if exact_mask is not None:
                k_linear = k_linear.masked_fill(exact_mask.unsqueeze(-1), 0)
            key_sum = k_linear.sum(dim=-2, keepdim=True)
            state = k_linear.transpose(-2, -1) @ v.float()
            mass = q_linear @ key_sum.transpose(-2, -1)
            out = (q_linear @ state) / mass.clamp_min(EPS)
        return out, mass

    def routed_readout(self, q, k, v, q_linear, k_linear, exact_mask, indices):
        linear_out, linear_mass = self.linear_memory(q_linear, k_linear, v, exact_mask)
        if indices is None:
            return linear_out.to(v.dtype)

        packed_k = gather_tokens(k, indices)
        packed_v = gather_tokens(v, indices)
        packed_valid = exact_mask.gather(-1, indices).unsqueeze(-2)
        row_has_exact = packed_valid.any(dim=-1, keepdim=True)
        chunks = []
        scale = 1 / math.sqrt(self.head_dim)
        for start in range(0, q.shape[-2], self.cfg.query_chunk):
            end = start + self.cfg.query_chunk
            scores = ((q[..., start:end, :] @ packed_k.transpose(-2, -1)) * scale).float()
            scores = scores.masked_fill(~packed_valid, -torch.inf)
            # Supply a finite dummy distribution for empty rows; their exact mass is zero.
            scores = torch.where(row_has_exact, scores, 0)
            exact_log_mass = scores.logsumexp(dim=-1, keepdim=True)
            exact_log_mass = exact_log_mass.masked_fill(~row_has_exact, -torch.inf)
            exact_out = scores.softmax(dim=-1).to(v.dtype) @ packed_v
            linear_log_mass = linear_mass[..., start:end, :].clamp_min(EPS).log()
            exact_weight = (exact_log_mass - linear_log_mass).sigmoid()
            chunks.append(exact_weight * exact_out.float()
                          + (1 - exact_weight) * linear_out[..., start:end, :])
        return torch.cat(chunks, dim=-2).to(v.dtype)

    def forward(self, x, collect_routing=False):
        batch, tokens, dim = x.shape
        q, k, v = (self.qkv(x).reshape(batch, tokens, 3, self.heads, self.head_dim)
                   .permute(2, 0, 3, 1, 4).unbind())
        mode = self.cfg.router
        q_exact, k_exact = (q, k) if mode == "linear" else (self.query_norm(q), self.key_norm(k))
        routing = None
        if mode == "softmax":
            out = F.scaled_dot_product_attention(q_exact, k_exact, v)
        else:
            q_linear, k_linear = q, k
            if self.cfg.adapter_rank:
                dq, dk = (self.adapter(x).reshape(batch, tokens, 2, self.heads, self.head_dim)
                          .permute(2, 0, 3, 1, 4).unbind())
                q_linear, k_linear = q + dq, k + dk
            q_linear = (1 + F.elu(self.linear_query_norm(q_linear).float())).clamp_min(EPS)
            k_linear = (1 + F.elu(self.linear_key_norm(k_linear).float())).clamp_min(EPS)

            exact_mask = indices = None
            if mode != "linear":
                count = min(tokens - 1, max(1, round(tokens * self.cfg.exact_ratio)))
                if mode == "random":
                    scores = torch.rand((batch, self.heads, tokens), device=x.device)
                else:
                    scores = self.router(x.detach()).transpose(-2, -1).float()

                if mode == "learned":
                    threshold = math.log(self.cfg.threshold / (1 - self.cfg.threshold))
                    exact_mask = scores.detach() > threshold
                    # PyTorch packing pads to the largest number of retained keys in this layer.
                    packed_width = int(exact_mask.sum(dim=-1).max().item())
                    if packed_width:
                        indices = exact_mask.float().topk(packed_width, dim=-1).indices
                else:
                    indices = scores.detach().topk(count, dim=-1).indices
                    exact_mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True)

                if collect_routing:
                    fraction = exact_mask.float().mean(dim=(-2, -1))
                    routing = LayerRouting(fraction)
                    if self.training and mode != "random":
                        routing.approximation_loss = self.approximation(
                            q_exact, k_exact, q_linear, k_linear, scores)
                        if mode == "learned":
                            soft_fraction = scores.sigmoid().mean(dim=(-2, -1))
                            routing.budget_fraction = fraction + (soft_fraction - soft_fraction.detach())

            out = self.routed_readout(q_exact, k_exact, v, q_linear, k_linear, exact_mask, indices)

        out = self.output_norm(out).transpose(1, 2).reshape(batch, tokens, dim)
        return self.projection(out * F.silu(self.gate(x))), routing


class ArkBlock(nn.Module):
    def __init__(self, dim, heads, cfg):
        super().__init__()
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = ArkAttention(dim, heads, cfg)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, collect_routing):
        out, routing = self.attention(self.attention_norm(x), collect_routing)
        x = x + out
        return x + self.mlp(self.mlp_norm(x)), routing


class ArkVision(nn.Module):
    def __init__(self, cfg, image_size, num_classes):
        super().__init__()
        dim, depth, heads = SIZES[cfg.size]
        self.feature_channels = (dim,)
        self.patch_size = 16
        self.patch_embed = nn.Conv2d(3, dim, self.patch_size, stride=self.patch_size)
        grid = image_size // self.patch_size
        self.position = nn.Parameter(torch.empty(1, dim, grid, grid))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(ArkBlock(dim, heads, cfg) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.collect_routing = False
        self._routing = []
        self.register_buffer("budget_weight", torch.tensor(1.0))
        self.register_buffer("budget_error_ema", torch.tensor(0.0))

    def forward_features(self, images):
        self._routing.clear()
        grid = self.patch_embed(images)
        height, width = grid.shape[-2:]
        position = self.position
        if position.shape[-2:] != (height, width):
            position = F.interpolate(position, size=(height, width), mode="bicubic", align_corners=False)
        x = (grid + position.to(grid.dtype)).flatten(2).transpose(1, 2)
        for block in self.blocks:
            x, routing = block(x, self.collect_routing)
            if routing is not None:
                self._routing.append(routing)
        features = self.norm(x).transpose(1, 2).reshape(grid.shape)
        return (features,)

    def forward(self, images):
        (features,) = self.forward_features(images)
        return self.head(features.mean(dim=(-2, -1)))

    def remove_classifier(self):
        self.head = nn.Identity()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        key = prefix + "position"
        position = state_dict.get(key)
        if position is not None and position.shape[-2:] != self.position.shape[-2:]:
            state_dict[key] = F.interpolate(
                position.float(), size=self.position.shape[-2:], mode="bicubic", align_corners=False,
            ).to(position.dtype)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )

    def take_routing_stats(self):
        routing, self._routing = self._routing, []
        return routing
