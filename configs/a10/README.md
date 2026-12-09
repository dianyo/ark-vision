# A10 experiment plan

These configs target the single A10 in the remote checkout at `~/ark-vision`. Runs write to `runs/a10`; the recipes use BF16 and seed 42. The commands below document the experiments for review.

## Dataset and environment prerequisites

| Dataset | Config | Remote data |
| --- | --- | --- |
| ImageNet-1K | `configs/a10/imagenet.toml` | `~/dianyo-fs/vision-compression/data/imagenet1k`. The five training archives and one validation archive are present. The split links need their local targets restored. |
| ADE20K | `configs/a10/ade20k.toml` | `~/dianyo-fs/vision-compression/data/ade20k/ADEChallengeData2016`. Both splits are extracted. |
| COCO 2017 | `configs/a10/coco.toml` | Set `COCO_ROOT` to a dataset root containing `train2017/`, `val2017/`, and both instance annotation files. |

Restore ImageNet from the existing archives when ready. This command uses the shared recovery helper, which verifies each archive hash and the split counts before making each split available. The output directory is on the host's local disk and matches the shared split links.

```bash
shared="$HOME/dianyo-fs/vision-compression"
imagenet="$shared/data/imagenet1k"
python3 "$shared/cv-native-code-d0ac8b2/scripts/restore_cv_imagenet.py" \
  --archives "$imagenet/downloads/hf-4603483700ee984ea9debe3ddbfdeae86f6489eb/data" \
  --source-metadata "$imagenet/hf_source.json" \
  --output "$HOME/vision-compression-active/imagenet1k" \
  --splits train val
```

Set up the [uv environments](../../README.md#remote-setup) before launching. The system CUDA toolkit is 13.0. VMamba and ViM use the CUDA toolkits matching their pinned PyTorch wheels when building the scan extensions. The shared project has a CUDA 12.1 toolkit candidate at `~/dianyo-fs/vision-compression/cv-native-code-d0ac8b2/.tools/cv-cuda121`. Check that it has the required headers and libraries before using it for VMamba. ViM needs a compatible CUDA 11.8 toolkit and its separate `.venv-vim`.

## ImageNet-1K classification

The Tiny runs use 224 × 224 inputs, microbatch 16, and 16 accumulation steps for an effective batch of 256. The one-epoch runs check readiness. Use 30 epochs for the comparison runs.

| Stage | Model or routing variant | Runs |
| --- | --- | ---: |
| Readiness | Ark-Tiny learned 10%, ViT-Tiny | 2 |
| Tiny backbone comparison | ConvNeXt-Tiny, ViT-Tiny, Swin-Tiny, VMamba-Tiny, ViM-Tiny | 5 |
| Tiny routing comparison | Learned threshold 10%, learned top-k 10%, random top-k 10%, full softmax, full linear | 5 |
| Scaling | The five external backbones and learned Ark at Small and Base, after a Tiny capacity check | 12 |

The learned top-k and random top-k runs use 20 exact keys per head at 224 pixels. The learned threshold run targets 10% and reports its measured retention.

```bash
# Readiness runs
ark-vision train --config configs/a10/imagenet.toml --epochs 1
ark-vision train --config configs/a10/imagenet.toml --epochs 1 --backbone vit

# Full Tiny comparison. Supply one listed backbone or router per invocation.
ark-vision train --config configs/a10/imagenet.toml --backbone vit
ark-vision train --config configs/a10/imagenet.toml --router learned_topk

# Example scaling configuration preserving the effective batch.
ark-vision train --config configs/a10/imagenet.toml --size small --batch-size 8 --accumulation 32
```

## Dense transfer

Start with Ark-Tiny learned 10% and ViT-Tiny, each initialized from its own completed ImageNet comparison checkpoint. The dense configs use 384 × 384 inputs, microbatch 2, and four accumulation steps for an effective batch of 8.

| Task | Models | Epochs | Runs |
| --- | --- | ---: | ---: |
| ADE20K semantic segmentation | Ark-Tiny, ViT-Tiny | 20 | 2 |
| COCO box detection | Ark-Tiny, ViT-Tiny | 12 | 2 |

```bash
# Set ARK_BEST and VIT_BEST to the corresponding completed ImageNet best.pt paths.
ark-vision train --config configs/a10/ade20k.toml --init-from "$ARK_BEST"
ark-vision train --config configs/a10/ade20k.toml --backbone vit --init-from "$VIT_BEST"
ark-vision train --config configs/a10/coco.toml --init-from "$ARK_BEST"
ark-vision train --config configs/a10/coco.toml --backbone vit --init-from "$VIT_BEST"
```

After training, use `ark-vision benchmark --checkpoint PATH --real-inputs --batch-sizes 1 8` on the same A10 for each checkpoint. Export results with `ark-vision compare --runs-dir runs/a10 --output runs/a10/comparison.csv`.
