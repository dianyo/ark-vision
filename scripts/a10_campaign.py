"""Run the staged single-A10 ImageNet experiment campaign from the checkout."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "dianyo-fs/vision-compression/data/imagenet1k"
CONFIG = "configs/a10/imagenet.toml"
MAIN = ".venv/bin/ark-vision"
VIM = ".venv-vim/bin/ark-vision"
ARCHIVED_LEARNED = "ark-learned"
BATCH_SWEEP = "batch-sweep"
TUNED_LEARNED = "ark-learned-no-accum"
EXTENDED_LEARNED = "ark-learned-40"
PREPARATION = (
    ("restore", "Restore ImageNet-1K from shared archives"),
    ("uv-setup", "Install uv and the main PyTorch environment"),
    ("vmamba-setup", "Prepare upstream VMamba CUDA wheels"),
    ("vim-setup", "Prepare upstream ViM CUDA wheels"),
)


@dataclass(frozen=True)
class Job:
    id: str
    title: str
    stage: str
    command: tuple[str, ...]
    gpu: bool = True
    epochs: int | None = None
    environment: str | None = None


def experiment_plan():
    readiness = "Readiness"
    evaluation = (MAIN, "evaluate", "--config", CONFIG, "--pretrained")
    training = (MAIN, "train", "--config", CONFIG)
    smoke = (".venv/bin/python", "-u", "scripts/a10_readiness.py")
    yield Job("ark-cpu-check", "Ark backward and validation smoke check", readiness, smoke, gpu=False)
    yield Job(
        "vit-cpu-check", "Published ViT validation smoke check", readiness,
        (*evaluation, "--backbone", "vit", "--device", "cpu", "--precision", "fp32",
         "--batch-size", "8", "--max-examples", "128", "--output-dir", "runs/a10-readiness"),
        gpu=False,
    )
    yield Job("ark-gpu-check", "Ark BF16 backward and validation smoke check", readiness,
              (*smoke, "--device", "cuda"))
    yield Job("ark-pilot", "Ark-Tiny one-epoch ImageNet run", readiness,
              (*training, "--epochs", "1", "--output-dir", "runs/a10-readiness"), epochs=1)
    for model in ("vit", "convnext", "swin", "vmamba", "vim"):
        command = (VIM, *evaluation[1:]) if model == "vim" else evaluation
        yield Job(model, f"Published {model} Tiny validation", "Backbone comparison",
                  (*command, "--backbone", model), environment=model if model in {"vmamba", "vim"} else None)
    yield Job(
        BATCH_SWEEP, "Measure Ark-Tiny batch sizes without accumulation", "Batch size tuning",
        (".venv/bin/python", "-u", "scripts/a10_batch_sweep.py", "--config", CONFIG),
    )
    learned = (*training, "--router", "learned", "--output-dir", "runs/a10/poc-no-accum")
    yield Job(TUNED_LEARNED, "Ark-Tiny learned threshold, epochs 1–30", "Ark-Tiny PoC",
              (*learned, "--epochs", "30"), epochs=30)
    yield Job(EXTENDED_LEARNED, "Ark-Tiny learned threshold, epochs 31–40 at minimum LR", "Ark-Tiny PoC",
              (*learned, "--epochs", "40", "--schedule-epochs", "30"), epochs=40)
    yield Job(
        "compare", "Export the ImageNet results", "Results",
        (MAIN, "compare", "--runs-dir", "runs/a10", "--output", "runs/a10/comparison.csv"), gpu=False,
    )


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def gpu_free_mib():
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        return int(result.splitlines()[0])
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None


class Campaign:
    def __init__(self, directory, free_mib):
        self.directory = directory
        self.free_mib = free_mib
        self.jobs = list(experiment_plan())
        self.path = directory / "state.json"
        self.sweep_report = directory / "batch-sweep.json"
        previous = {}
        if self.path.is_file():
            previous = {item["id"]: item for item in json.loads(self.path.read_text())["items"]}
        self.items = {}
        for name, title in PREPARATION:
            self.items[name] = previous.get(
                name, {"id": name, "title": title, "stage": "Preparation", "status": "waiting", "log": f"{name}.log"},
            )
        for job in self.jobs:
            if job.id == BATCH_SWEEP:
                self.archive_learned_run(previous)
            item = previous.get(job.id, {
                "id": job.id, "status": "queued",
                "command": list(job.command), "log": f"{job.id}.log", "epochs": job.epochs,
            })
            if (job.id == "compare" and item["status"] == "complete"
                    and previous.get(EXTENDED_LEARNED, {}).get("status") != "complete"):
                item = {"id": job.id, "status": "queued", "command": list(job.command), "log": f"{job.id}.log"}
            self.items[job.id] = {**item, "title": job.title, "stage": job.stage}

    def archive_learned_run(self, previous):
        logfile = f"{ARCHIVED_LEARNED}.log"
        archived = previous.get(ARCHIVED_LEARNED)
        if archived is None and not (self.directory / logfile).is_file():
            return
        item = dict(archived or {"id": ARCHIVED_LEARNED, "log": logfile, "epochs": 30})
        if item.get("status") != "suspended":
            item["note"] = "Suspended when the campaign switched to training without gradient accumulation."
        item.update(
            title="Ark-Tiny learned threshold with gradient accumulation",
            stage="Prior run",
            status="suspended",
        )
        item.setdefault("finished_at", timestamp())
        self.items[ARCHIVED_LEARNED] = item

    def publish(self, notice):
        state = {
            "campaign": "Ark-Vision ImageNet-1K on A10",
            "updated_at": timestamp(),
            "notice": notice,
            "items": list(self.items.values()),
        }
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(self.path)

    def preparation(self):
        for key, _ in PREPARATION:
            item = self.items[key]
            exit_file = self.directory / f"{key}.exit"
            log = self.directory / f"{key}.log"
            if exit_file.is_file():
                code = int(exit_file.read_text().strip())
                item["status"] = "complete" if code == 0 else "failed"
                item.setdefault("finished_at", timestamp())
                item["note"] = "Verified" if code == 0 else f"Exited with status {code}. See the log."
            elif log.is_file():
                item["status"] = "running"
                item.setdefault("started_at", timestamp())
                item.pop("finished_at", None)
                item.pop("note", None)
                script_path = (self.directory / f"{key}.sh").relative_to(ROOT)
                item["command"] = ["bash", str(script_path)]

    def wait_for(self, job):
        item = self.items[job.id]
        needed = ["uv-setup"]
        if job.environment:
            needed.append(f"{job.environment}-setup")
        needs_train_split = job.epochs is not None or job.id == BATCH_SWEEP
        if needs_train_split:
            needed.append("restore")
        while True:
            self.preparation()
            failure = next((key for key in needed if self.items[key]["status"] == "failed"), None)
            if failure:
                item.update(status="blocked", note=f"{self.items[failure]['title']} failed.")
                self.publish(item["note"])
                return False
            if any(self.items[key]["status"] != "complete" for key in needed):
                note = "Waiting for " + ", ".join(self.items[key]["title"] for key in needed
                                                 if self.items[key]["status"] != "complete")
            elif job.id != "compare" and not (DATA / "val").is_dir():
                if self.items["restore"]["status"] == "failed":
                    item.update(status="blocked", note="ImageNet validation restoration failed.")
                    self.publish(item["note"])
                    return False
                note = "Waiting for the restored ImageNet validation split."
            elif needs_train_split and not (DATA / "train").is_dir():
                note = "Waiting for the restored ImageNet training split."
            elif job.gpu and ((free := gpu_free_mib()) is None or free < self.free_mib):
                current = "unknown" if free is None else f"{free:,} MiB"
                note = f"A10 free memory is {current}. Waiting for at least {self.free_mib:,} MiB."
            else:
                return True
            item.update(status="waiting", note=note)
            self.publish(note)
            time.sleep(20)

    @staticmethod
    def environment(job):
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        if job.environment == "vmamba":
            env["ARK_VMAMBA_ROOT"] = str(ROOT / "third_party/VMamba")
        if job.environment == "vim":
            vim_root = ROOT / "third_party/Vim"
            env["ARK_VIM_ROOT"] = str(vim_root)
            upstream_mamba = str(vim_root / "mamba-1p1p1")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (upstream_mamba, env.get("PYTHONPATH"))))
        return env

    @staticmethod
    def resume_checkpoint(log_path):
        if not log_path.exists():
            return None
        for line in reversed(log_path.read_text(errors="replace").splitlines()):
            if line.startswith("Run directory: "):
                folder = (ROOT / line.removeprefix("Run directory: ")).resolve()
                if folder.is_relative_to(ROOT / "runs") and (folder / "last.pt").is_file():
                    return folder / "last.pt"
                return None
        return None

    def selected_batch_size(self):
        result = json.loads(self.sweep_report.read_text())
        if not isinstance(result, dict) or result.get("status") != "complete":
            raise ValueError(f"The batch sweep did not finish successfully. See {self.sweep_report}.")
        size = result.get("selected_batch_size")
        if type(size) is not int or size < 1:
            raise ValueError(f"Expected a positive integer selected_batch_size in {self.sweep_report}.")
        return size

    def configure_batch_command(self, job):
        item = self.items[job.id]
        if job.id == BATCH_SWEEP:
            reference = self.resume_checkpoint(self.directory / f"{ARCHIVED_LEARNED}.log")
            if reference is None:
                reference = self.resume_checkpoint(self.directory / "ark-pilot.log")
            if reference is None:
                item.update(status="blocked", note="Batch tuning needs a checkpoint from the suspended run or pilot.")
                self.publish(item["note"])
                return False
            item["command"] = [
                *job.command, "--reference-checkpoint", str(reference.relative_to(ROOT)),
                "--output", str(self.sweep_report.relative_to(ROOT)),
            ]
        elif job.id in {TUNED_LEARNED, EXTENDED_LEARNED}:
            try:
                size = self.selected_batch_size()
                previous_command = item["command"]
                if "--batch-size" in previous_command:
                    previous_size = previous_command[previous_command.index("--batch-size") + 1]
                    if previous_size != str(size) and self.resume_checkpoint(self.directory / item["log"]):
                        raise ValueError(f"The new run's checkpoint uses batch {previous_size}. The sweep reports {size}.")
            except (OSError, ValueError) as error:
                item.update(status="blocked", note=f"Cannot select the training batch. {error}")
                self.publish(item["note"])
                return False
            item["command"] = [*job.command, "--batch-size", str(size), "--accumulation", "1"]
        return True

    def run(self, job):
        item = self.items[job.id]
        log_path = self.directory / item["log"]
        command = list(item["command"])
        if "train" in command:
            if "--resume" in command:
                command = command[:command.index("--resume")]
            if job.id == EXTENDED_LEARNED:
                # Both stages share one run. Never silently start a fresh 40-epoch run.
                checkpoint = self.resume_checkpoint(self.directory / self.items[TUNED_LEARNED]["log"])
                if checkpoint is None:
                    item.update(status="blocked", note="The 30-epoch Ark-Tiny checkpoint is missing.")
                    self.publish(item["note"])
                    return False
            else:
                checkpoint = self.resume_checkpoint(log_path)
            if checkpoint:
                command += ["--resume", str(checkpoint.relative_to(ROOT))]
        note = None
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n[{timestamp()}] $ {shlex.join(command)}\n")
            log.flush()
            item.update(command=command, status="running", started_at=timestamp(), note=None)
            item.pop("finished_at", None)
            self.publish(f"{job.stage} · {job.title}")
            try:
                process = subprocess.Popen(
                    command, cwd=ROOT, env=self.environment(job), stdout=log, stderr=subprocess.STDOUT,
                )
                try:
                    while True:
                        try:
                            code = process.wait(timeout=15)
                            break
                        except subprocess.TimeoutExpired:
                            self.preparation()
                            self.publish(f"{job.stage} · {job.title}")
                except KeyboardInterrupt:
                    if process.poll() is None:
                        process.terminate()
                    process.wait()
                    code = 130
            except OSError as error:
                log.write(f"{error}\n")
                code = 127
            if code == 0 and job.id == BATCH_SWEEP:
                try:
                    size = self.selected_batch_size()
                except (OSError, ValueError) as error:
                    log.write(f"Invalid batch sweep result. {error}\n")
                    code = 1
                else:
                    note = f"Selected batch {size} without gradient accumulation. Results in batch-sweep.json."
            log.write(f"[{timestamp()}] Exit status {code}\n")
        item.update(status="complete" if code == 0 else "failed", finished_at=timestamp(), note=note)
        if code:
            item["note"] = f"Exit status {code}. Subsequent stages are paused."
        self.preparation()
        self.publish(f"{job.title} · {item['status']}")
        return code == 0

    def retry_smaller_pilot(self, job):
        if job.id != "ark-pilot":
            return False
        item = self.items[job.id]
        log_path = self.directory / item["log"]
        if self.resume_checkpoint(log_path):
            return False
        log = log_path.read_text(errors="replace").rsplit("] $ ", 1)[-1]
        if "cuda out of memory" not in log.lower():
            return False
        command = list(item["command"])
        if "--batch-size" in command:
            index = command.index("--batch-size")
            batch = int(command[index + 1])
            command = command[:index]
        else:
            batch = 16
        if batch <= 4:
            return False
        batch //= 2
        command += ["--batch-size", str(batch), "--accumulation", str(256 // batch)]
        note = f"Retrying after CUDA ran out of memory at a microbatch of {batch * 2}."
        item.update(command=command, status="waiting", note=note)
        self.publish(note)
        return True

    def execute(self):
        for job in self.jobs:
            if self.items[job.id]["status"] == "complete":
                continue
            if not self.configure_batch_command(job):
                return 1
            while self.wait_for(job):
                if self.run(job):
                    break
                if not self.retry_smaller_pilot(job):
                    return 1
            else:
                return 1
        self.publish("All ImageNet stages completed. See runs/a10/comparison.csv.")
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=Path("runs/a10/campaign"))
    parser.add_argument("--min-free-mib", type=int, default=15360)
    parser.add_argument("--wait-for-controller", action="store_true",
                        help="Queue behind an active controller and re-read completed stages after it exits.")
    args = parser.parse_args()
    directory = (ROOT / args.campaign_dir).resolve()
    if not directory.is_relative_to(ROOT / "runs"):
        parser.error("The campaign directory must be inside runs/.")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not args.wait_for_controller:
                parser.exit(1, "A campaign controller is already running.\n")
            print(f"[{timestamp()}] Waiting for the active campaign controller to finish.", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        return Campaign(directory, args.min_free_mib).execute()


if __name__ == "__main__":
    raise SystemExit(main())
