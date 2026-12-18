import json
import os
import platform
import subprocess
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from common.checkpoint import atomic_writer

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def json_write(path, data):
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with atomic_writer(path, "w") as file:
        file.write(text)


def source_digest():
    paths = [ROOT / "train.py", ROOT / "evaluate.py", *ROOT.glob("requirements*.txt")]
    for folder, pattern in (("algorithms", "*.py"), ("common", "*.py"),
                            ("scripts", "*.py"), ("configs", "*.yaml")):
        paths.extend((ROOT / folder).glob(pattern))
    digest = sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def command_value(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, cwd=ROOT, check=True,
                              timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class RunLog:
    def __init__(self, cfg, device, resume):
        label = "rnd_on" if cfg.rnd else "rnd_off"
        uid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        self.path = (Path(cfg.output_dir) / "MontezumaRevenge" / cfg.algo / label /
                     f"seed_{cfg.seed}" / uid)
        self.path.mkdir(exist_ok=False, parents=True)
        with atomic_writer(self.path / "config.yaml", "w") as file:
            yaml.safe_dump(asdict(cfg), file, sort_keys=True)
        rev = command_value(["git", "rev-parse", "HEAD"])
        changes = command_value(["git", "status", "--porcelain", "--untracked-files=no"]) if rev else None
        cpu = (command_value(["sysctl", "-n", "machdep.cpu.brand_string"])
               if platform.system() == "Darwin" else command_value(["lscpu", "-J"]))
        if cpu and platform.system() == "Linux":
            cpu = next((entry["data"] for entry in json.loads(cpu)["lscpu"]
                        if entry["field"] == "Model name:"), None)
        self.meta = {
            "algorithm": cfg.algo, "rnd": cfg.rnd, "seed": cfg.seed, "env_id": cfg.env_id,
            "run_id": uid, "status": "running", "started_at": now(), "git_commit": rev,
            "git_dirty_tracked": bool(changes) if changes is not None else None,
            "source_sha256": source_digest(), "cpu": cpu or platform.processor() or platform.machine(),
            "python": platform.python_version(), "platform": platform.platform(),
            "device": str(device), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "gpu": (torch.cuda.get_device_name(device) if device.type == "cuda"
                    else cpu if device.type == "mps" else None),
            "packages": {x: version(x) for x in ("gymnasium", "ale-py", "numpy",
                         "opencv-python-headless", "tensorboard", "PyYAML", "pandas", "matplotlib")},
            "evaluation_seeds": list(range(cfg.eval_seed, cfg.eval_seed + cfg.eval_episodes)),
            "environment": {"frameskip_ale": 1, "action_repeat": 4, "stack": 4,
                            "sticky_probability": .25, "noops": 0, "life_loss_terminal": False,
                            "full_action_space": False, "episode_cap_frames": cfg.episode_cap,
                            "raw_rewards_for_reporting": True, "training_clip": [-1, 1],
                            "position_metric": "disabled_unvalidated"},
            "resume_checkpoint": str(resume) if resume else None,
        }
        json_write(self.path / "metadata.json", self.meta)
        with ExitStack() as stack:
            self.writer = stack.enter_context(SummaryWriter(self.path / "tensorboard"))
            self.files = {name: stack.enter_context((self.path / f"{name}.jsonl").open("a", buffering=1))
                          for name in ("metrics", "episodes", "evaluations", "segments")}
            self._resources = stack.pop_all()

    def row(self, table, row):
        self.files[table].write(json.dumps(row, allow_nan=False) + "\n")
        if table == "metrics":
            for key, value in row.items():
                if key != "step" and type(value) in (float, int):
                    self.writer.add_scalar(key, value, row["step"])
        elif table == "episodes":
            self.writer.add_scalar("episodes/raw_return", row["raw_return"], row["step"])

    def evaluation_scalar(self, step, scores):
        self.writer.add_scalar("evaluation/raw_return", sum(scores) / len(scores), step)

    def flush(self):
        for file in self.files.values():
            file.flush()
            os.fsync(file.fileno())
        self.writer.flush()

    @staticmethod
    def parent_manifest(resume, expected_run_id):
        source = Path(resume).resolve().parent.parent
        manifest = source / "metadata.json"
        if not manifest.is_file():
            return None
        meta = json.loads(manifest.read_text())
        if meta.get("run_id") != expected_run_id:
            raise ValueError(f"History manifest does not belong to checkpoint run {expected_run_id}")
        return meta

    def history_bytes(self):
        return {name: file.tell() for name, file in self.files.items()}

    def copy_history(self, resume, start, expected_bytes=None):
        source = Path(resume).resolve().parent.parent
        missing, evaluations = [], {}
        for table in self.files:
            prior = source / f"{table}.jsonl"
            if not prior.is_file():
                missing.append(table)
                continue
            limit = expected_bytes[table] if expected_bytes is not None else None
            if limit is not None and prior.stat().st_size < limit:
                raise ValueError(f"History shorter than checkpoint offset: {prior}")
            with prior.open("rb") as file:
                while limit is None or file.tell() < limit:
                    line = file.readline()
                    if not line or (limit is None and not line.endswith(b"\n")):
                        break  # legacy checkpoint: ignore a torn trailing line
                    event = json.loads(line)
                    if event["step"] > start:
                        break
                    self.row(table, event)
                    if table == "evaluations":
                        evaluations.setdefault(event["step"], []).append(event["raw_return"])
        for step, scores in evaluations.items():
            self.evaluation_scalar(step, scores)
        return missing

    def finish(self, status, summary):
        try:
            self.flush()
            json_write(self.path / "summary.json", summary | {"status": status})
            json_write(self.path / "metadata.json", self.meta | {"status": status, "ended_at": now()})
        finally:
            self._resources.close()
