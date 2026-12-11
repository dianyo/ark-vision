# Ark-Vision

Ark-Vision implements bidirectional Ark attention and a single-GPU benchmark for image classification, box detection, and semantic segmentation. Train classifiers on the shared ImageNet-1K dataset and transfer their backbones to COCO and ADE20K. TensorBoard tracks training locally on the remote machine. Checkpoints, metrics, and benchmark records are stored alongside its event files.

## Remote setup

The [A10 experiment plan](configs/a10/README.md) records the shared dataset paths, readiness checks, and comparison configs for the current remote.

On the Linux remote, use `uv` to manage Python and the virtual environments. The default environment uses Python 3.11 and PyTorch 2.2.2 with CUDA 12.1. Select a build compatible with the remote NVIDIA driver. [Install uv](https://docs.astral.sh/uv/getting-started/installation/) · [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu121 \
  'torch==2.2.2+cu121' 'torchvision==0.17.2+cu121'
uv pip install -e .

export IMAGENET_ROOT=/path/to/shared/imagenet-1k
export COCO_ROOT=/path/to/shared/coco2017
export ADE20K_ROOT=/path/to/shared/ADEChallengeData2016
```

Each path can also be passed with `--data-root` or set in the relevant TOML file. COCO and ADE20K are only needed for their respective tasks. Point each variable to the extracted dataset root with the following layout.

| Config | Dataset layout | Default crop or resize | PoC epochs | Quality metrics |
| --- | --- | ---: | ---: | --- |
| `configs/imagenet.toml` | `train/<class>/` and `val/<class>/` with matching class folder names | 224 × 224 | 30 | Top-1 and top-5 accuracy |
| `configs/coco.toml` | `train2017/`, `val2017/`, and `annotations/instances_{train,val}2017.json` | 512 × 512 | 12 | Box AP across IoU .50 to .95, AP50, AP75 |
| `configs/ade20k.toml` | `images/{training,validation}/` and paired label PNGs in `annotations/{training,validation}/` | 512 × 512 | 20 | 150-class mIoU and pixel accuracy |

COCO uses a shared single-scale Faster R-CNN head. ADE20K uses a shared lightweight semantic decoder and ignores unlabeled pixels. Both heads consume the final feature map resampled to stride 16 where needed. [COCO evaluation](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/detection-eval.htm) · [ADE20K Scene Parsing](https://ade20k.csail.mit.edu/)

## Train and evaluate

```bash
ark-vision train --config configs/imagenet.toml \
  --backbone ark --size tiny --router learned --exact-ratio 0.10 \
  --batch-size 32 --accumulation 8 --seed 42

ark-vision train --config configs/imagenet.toml \
  --backbone vit --size tiny --batch-size 32 --accumulation 8 --seed 42

ARK_BEST='runs/example-run/best.pt'   # Replace this with the actual checkpoint path.
ark-vision evaluate --checkpoint "$ARK_BEST" --device cuda
ark-vision train --config configs/coco.toml --backbone ark --size tiny --init-from "$ARK_BEST"
ark-vision train --config configs/ade20k.toml --backbone ark --size tiny --init-from "$ARK_BEST"
```

Use `--init-from` with a classification checkpoint for the same backbone, size, and Ark settings. The dense runs resize positional weights to their input grid where needed. To resume an interrupted run, repeat its original training command with `--resume` pointing to `last.pt` and omit `--init-from`. The configs also accept overrides for `--image-size`, `--epochs`, and `--precision`. Image sizes are multiples of 32.

To continue a completed 30-epoch run through epoch 40, repeat its command with `--resume path/to/last.pt --epochs 40 --schedule-epochs 30`. Keep the other training settings unchanged. This saves `epoch-30.pt`, restores the optimizer and random states, and holds the original minimum learning rate for epochs 31–40. The same command resumes an interrupted extension.

Available backbones are `ark`, `convnext` (ConvNeXt v1), `vit` (ViT/16), `swin` (Swin Transformer v1), `vmamba` (VMamba), and `vim` (Vision Mamba). Each has `tiny`, `small`, and `base` variants. These are family-specific names. Compare the recorded parameter counts when choosing models at a similar scale. ConvNeXt, ViT, and Swin use `timm==1.0.22`. [timm source](https://github.com/huggingface/pytorch-image-models/tree/v1.0.22)

### VMamba and ViM setup

The two Mamba baselines load their authors’ model code and compiled scan kernels. Use `.venv` for VMamba and `.venv-vim` for ViM because they require different `mamba_ssm` implementations. Run the CLI from the activated environment. For each benchmark campaign, record the upstream commit hashes, CUDA toolkit version, and installed packages from `uv pip freeze`.

- **VMamba.** Use the standalone upstream `vmamba.py` and `mamba-ssm==2.2.4` with its compiled `selective_scan_cuda` extension. The upstream wheel example targets Python 3.10. For the Python 3.11 environment above, build against the installed PyTorch using the matching CUDA toolkit or use a wheel that matches Python, PyTorch, CUDA, and the C++ ABI. [VMamba setup](https://github.com/MzeroMiko/VMamba#-use-vmamba-with-only-one-file-and-in-fewest-steps-) · [Mamba v2.2.4](https://github.com/state-spaces/mamba/releases/tag/v2.2.4)

  ```bash
  source .venv/bin/activate
  git clone https://github.com/MzeroMiko/VMamba.git ../VMamba
  export ARK_VMAMBA_ROOT="$PWD/../VMamba"
  uv pip install setuptools packaging ninja wheel fvcore einops
  MAMBA_FORCE_BUILD=TRUE uv pip install --no-build-isolation 'mamba-ssm==2.2.4'
  ```

- **ViM.** Create a fresh Python 3.11 environment with PyTorch 2.1.1, torchvision 0.16.1, and the CUDA 11.8 toolkit. The bundled Mamba implementation supplies the bidirectional scan used by ViM. The setuptools pin preserves the build API used by PyTorch 2.1.1. [ViM setup](https://github.com/hustvl/Vim#envs-for-pretraining) · [PyTorch extension builder](https://github.com/pytorch/pytorch/blob/v2.1.1/torch/utils/cpp_extension.py#L26)

  ```bash
  uv venv --python 3.11 .venv-vim
  source .venv-vim/bin/activate
  uv pip install --index https://download.pytorch.org/whl/cu118 \
    'torch==2.1.1+cu118' 'torchvision==0.16.1+cu118'
  uv pip install -e .
  git clone https://github.com/hustvl/Vim.git ../Vim
  export ARK_VIM_ROOT="$PWD/../Vim"
  uv pip install 'setuptools==69.5.1' packaging ninja wheel einops 'transformers==4.35.2'
  CAUSAL_CONV1D_FORCE_BUILD=TRUE uv pip install --no-build-isolation "$ARK_VIM_ROOT/causal-conv1d"
  MAMBA_FORCE_BUILD=TRUE uv pip install --no-build-isolation "$ARK_VIM_ROOT/mamba-1p1p1"
  ```

### Ark routing variants

Ark-Tiny, Ark-Small, and Ark-Base use widths 192, 384, and 768 with 12 blocks and 16-pixel patches. Every patch query reads both memories in a routed layer. The router assigns key/value tokens independently per head to exact softmax or an FP32 linear memory using the `1 + ELU` feature map. Both branches contribute to one normalization denominator. The attention block uses separate Q/K RMSNorm per branch, optional low-rank Q/K adapters for the linear branch, and output RMSNorm followed by a swish gate. [Ark paper, Section 3](https://arxiv.org/html/2612.06276v1#S3)

| `--router` | Experiment |
| --- | --- |
| `learned` | Hard threshold routing. During training, a KL objective uses a detached full-softmax teacher on sampled queries. An adaptive pooled penalty increases when retention exceeds `--exact-ratio`. |
| `learned_topk` | A trainable router with fixed per-head retention and the sampled KL objective. |
| `random` | Random assignment with the same fixed per-head retention as `learned_topk`. |
| `linear` | Linear memory for every key/value token. |
| `softmax` | Full bidirectional softmax within the same Ark block. |

Include `softmax`, `linear`, and `random` as controls when testing learned routing. Report observed retention with performance. The threshold path synchronizes with the host to size the packed exact keys and pads to the maximum retained count in each layer. This PyTorch reference measures the cost of that implementation. The block uses bidirectional attention without causal decay, and Ark-specific fused kernels are future work.

## Track and compare runs

Start TensorBoard on the remote machine from the checkout, then forward the port from your laptop. Open `http://localhost:6006` on your laptop. TensorBoard reads the event files directly and runs without a hosted account. [TensorBoard with PyTorch](https://docs.pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html)

```bash
# On the remote machine
tensorboard --logdir runs --host 127.0.0.1 --port 6006

# On your laptop
ssh -N -L 6006:127.0.0.1:6006 your-remote-host
```

Each training directory contains `config.json`, `history.jsonl`, `summary.json`, `last.pt`, `best.pt`, and TensorBoard events. Track loss, learning rate, validation metrics, training images per second, and peak allocated CUDA memory in TensorBoard. Ark runs also log the exact-token fraction and router losses. `best.pt` is selected by top-1, box AP, or mIoU for the respective task.

```bash
ark-vision benchmark --checkpoint "$ARK_BEST" \
  --batch-sizes 1 8 --precision bf16 --device cuda --warmup 20 --iterations 100

ark-vision benchmark --config configs/imagenet.toml \
  --backbone vit --size tiny --image-size 384 --batch-sizes 1 8 --output-dir runs

ark-vision compare --runs-dir runs --output runs/comparison.csv
```

Use a checkpoint for trained-model timing. Supplying a config with no checkpoint measures a randomly initialized model, which is useful for an initial capacity check. The benchmark loads synthetic inputs by default. Add `--real-inputs` to time validation images, especially for detection where proposal and postprocessing workloads depend on image content. Both modes time resident inputs through the task’s prediction path.

The benchmark JSON records warmed p50 and p95 latency in milliseconds per batch, sustained images per second at each batch size, and peak CUDA allocated and reserved memory in MiB. It also records GPU identity, precision, and the input source. Ark measures its retained exact-token fraction on the benchmark batch after timing. The comparison CSV keeps training summaries, validation evaluations, and individual inference measurements. Match records by `run_id` and check the checkpoint and input size when pairing accuracy with timing. [PyTorch CUDA timing](https://docs.pytorch.org/docs/stable/notes/cuda.html)

Start with Tiny at 224 pixels and a common training recipe. Keep input size, precision, optimizer schedule, effective training batch, and checkpoint lineage fixed when comparing backbones. Use one GPU SKU and matching software versions for timing wherever the kernel builds permit it. Run a common ViT anchor in both environments if VMamba and ViM require different stacks, and report the environments with the results. Treat the short schedules as PoC results. After the Tiny comparison, advance selected variants to Small and Base, then time them at a higher fixed resolution to study scaling with patch count.

Use the **A10 24 GB** for initial Tiny pilots and lighter transfer runs. Prefer a full **A100 40 GB or 80 GB** for the shared comparison, longer ImageNet schedules, and higher-resolution dense training. The 80 GB version gives Base models more room for larger batches. If a training batch does not fit, lower the microbatch and raise gradient accumulation to preserve the effective batch. Keep the inference batch sizes fixed across the models you compare. [NVIDIA A10](https://www.nvidia.com/en-us/data-center/products/a10-gpu/) · [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/)

## After the PoC

- Compare classification errors by class and example ID, decompose COCO AP errors by category and object size, and inspect ADE20K confusions. Collect per-example predictions from the same validation splits and checkpoints in the future analysis. [TIDE](https://github.com/dbolya/tide)
- Add MambaVision to a follow-up comparison for a backbone that combines Mamba mixers and self-attention in a fixed architecture. [MambaVision](https://github.com/NVlabs/MambaVision)
- Fit a small depth decoder on frozen features for NYU Depth V2. Pair that with SPair-71k semantic correspondence to test spatial features under viewpoint changes. Both can start with frozen encoders and small heads. [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) · [SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/) · [DINOv3 dense evaluation](https://github.com/facebookresearch/dinov3)
- Evaluate zero-shot instance retrieval with pooled embeddings on Revisited Oxford and Paris. This checks representation quality without another backbone training run. [Revisited Oxford and Paris](https://cmp.felk.cvut.cz/revisitop/)
- Try a small vision-language experiment with SmolVLM LoRA, or train a lightweight projector between a frozen Ark encoder and a frozen language model for one domain. Keep the multimodal training budget separate from the vision benchmark. [SmolVLM](https://huggingface.co/blog/smolvlm)
