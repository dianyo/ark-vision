# A10 ImageNet campaign

The campaign runs in `~/ark-vision` on one A10. It evaluates published checkpoints for the external backbones and trains Ark-Tiny. [ImageNet configuration](imagenet.toml) · [Campaign controller](../../scripts/a10_campaign.py)

| Stage | Jobs |
| --- | --- |
| Readiness | Ark backward and validation smoke check on CPU, published DeiT-Tiny validation on 128 images on CPU, Ark backward and validation smoke check in BF16 on the A10, then one full ImageNet epoch for Ark-Tiny. |
| Backbone comparison | Full ImageNet validation for published Tiny checkpoints from DeiT (ViT), ConvNeXt, Swin, VMamba, and ViM. |
| Batch size tuning | Time real ImageNet training batches in BF16 with one optimizer update per batch. Select the fastest stable batch size. |
| Ark-Tiny PoC | Train Ark-Tiny for 30 epochs at the selected batch size with learned threshold routing and a 10% exact-key target. Continue the same run through epoch 40 at the minimum learning rate. |
| Results | Export the ImageNet records to `runs/a10/comparison.csv`. |

Ark training uses 224 × 224 inputs, BF16, and seed 42. The fresh run uses one optimizer update per batch. Its TensorBoard events and checkpoints go to `runs/a10/poc-no-accum`, and the batch sweep writes `runs/a10/campaign/batch-sweep.json`. The learned threshold run records its measured retention. Published baselines carry their checkpoint source in the evaluation results. Their scores reflect their published training recipes.

The first stage warms up to 0.0005 over five epochs and decays to 0.000001 by the end of epoch 30. The extension preserves `epoch-30.pt` and continues from `last.pt` at 0.000001 for ten more epochs. The global step, AdamW state, validation history and TensorBoard run continue across the boundary. The logs are `ark-learned-no-accum.log` for epochs 1–30 and `ark-learned-40.log` for epochs 31–40.

## Follow progress

Forward the loopback services over SSH from your laptop. Use the identity and SSH destination for your remote.

```bash
ssh -N -o ExitOnForwardFailure=yes -i /path/to/ssh-key \
  -L 8765:127.0.0.1:8765 -L 6006:127.0.0.1:6006 ubuntu@REMOTE_HOST
```

- [Campaign progress](http://127.0.0.1:8765) shows the current stage, the commands already run, the latest logs, and progress within a running command.
- [TensorBoard](http://127.0.0.1:6006) shows the Ark training curves. The pilot is in `runs/a10-readiness` and the fresh PoC is in `runs/a10/poc-no-accum`.

On the remote, you can watch the same campaign in a terminal or attach to the controller. Use `Ctrl-b`, then `d` to detach from tmux and leave it running.

```bash
cd ~/ark-vision
python3 scripts/a10_progress.py --watch
tmux attach -t ark-a10-campaign
```

The controller records state in `runs/a10/campaign/state.json` and writes one log per job in the same folder. It waits for the prerequisites and at least 15,360 MiB of free GPU memory by default. It retries pilot CUDA memory errors with a smaller microbatch down to four images. Other failures pause subsequent stages. After fixing the failure, restart the controller once its old session has exited. Completed jobs are skipped and interrupted training resumes from its last checkpoint when available.

```bash
tmux new-session -d -s ark-a10-campaign \
  'cd "$HOME/ark-vision" && uv run --no-sync python -u scripts/a10_campaign.py'
```

When upgrading a running 30-epoch campaign, queue the updated controller once in a second tmux session with `--wait-for-controller`. It waits for the active controller to release its lock, reloads the completed jobs, then runs the extension and refreshes the comparison CSV. The progress viewer shows the extension after the handoff.

## Restore and setup logs

The shared ImageNet root is `~/dianyo-fs/vision-compression/data/imagenet1k`. The restore job reads the existing five training archives and one validation archive. The recovery helper checks the archive hashes and split counts, then writes extracted data to `~/vision-compression-active/imagenet1k`, which is the target of the shared split links.

| Preparation | Log under `runs/a10/campaign/` | tmux session |
| --- | --- | --- |
| ImageNet restoration | `restore.log` | `ark-imagenet-restore` |
| uv and main PyTorch environment | `uv-setup.log` | `ark-uv-setup` |
| VMamba upstream model and scan wheel | `vmamba-setup.log` | `ark-vmamba-setup` |
| ViM upstream model and scan wheels | `vim-setup.log` | `ark-vim-setup` |

Use the host's installed `uv` for [the main `.venv`](../../README.md#remote-setup) and all dependency installation. The [baseline setup script](../../scripts/a10_baseline_env.sh) installs the published scan wheels for the matching PyTorch runtime and uses a separate `.venv-vim` for ViM. The viewer and TensorBoard services run in `ark-a10-progress` and `ark-tensorboard`.

## Follow-up experiments

[ADE20K](ade20k.toml) and [COCO](coco.toml) remain available for a separate dense transfer campaign. Their A10 configs use 384 × 384 inputs and an effective batch of 8. ADE20K is extracted at `~/dianyo-fs/vision-compression/data/ade20k/ADEChallengeData2016`. COCO requires `COCO_ROOT` with `train2017/`, `val2017/`, and both instance annotation files. Small and Base scaling can follow the Tiny comparison.
