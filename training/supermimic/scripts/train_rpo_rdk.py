"""Train RPO v2 SuperMimic policy for real-robot RDK X5 roboparty_deploy deployment.

Key Sim2Real features:
- actor_obs = 'proprio' with 5-frame history (100 ms sensor window)
- Dual-encoder distillation: 10-frame future 'motion' anchor encoder regularizes
  causal 5-frame 'rdk_motion' encoder (consumes exact roboparty_deploy motion_command:46)
- 250 Hz physics substep (dt=0.004, decimation=5 -> 50 Hz policy)
- Automatic single-input ONNX export to rdk_x5_deploy_bundle/models/
"""
from __future__ import annotations

import os

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import dataclasses
import json
from dataclasses import asdict
from pathlib import Path

import torch

from export_rdk_onnx import export_rdk_motion_onnx
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.rpo import ROOT, rpo_rdk_env_cfg
from supermimic.tasks.task_spec import RdkMotionTaskCfg, TasksCfg


class RdkLocalRunner(SuperMimicRunner):
  def __init__(self, *args, rdk_onnx_out: Path | None = None, motion_file: str = "", **kwargs):
    self.rdk_onnx_out = rdk_onnx_out
    self.motion_file_str = motion_file
    super().__init__(*args, **kwargs)

  def _init_wandb(self, log_dir: Path, name_suffix: str = "") -> None:
    self.output_dir = log_dir
    Path("outputs").mkdir(exist_ok=True)
    (log_dir / "run_config.json").write_text(
      json.dumps(
        {"runner_cfg": asdict(self.cfg), "motion_file": self.motion_file_str},
        indent=2,
      )
    )
    (Path("outputs") / f"latest_{self.cfg.run_name}.txt").write_text(
      str(log_dir.resolve())
    )
    super()._init_wandb(log_dir, name_suffix)
    original_log = self.logger.log

    def log(*args, **kwargs):
      original_log(*args, **kwargs)
      row = {
        "iteration": kwargs["it"] * self.cfg.log_interval,
        "env_steps": self.logger.tot_timesteps,
      }
      row.update({k: float(v) for k, v in kwargs["loss_dict"].items()})
      if self.logger.lenbuffer:
        row["mean_episode_length"] = sum(self.logger.lenbuffer) / len(
          self.logger.lenbuffer
        )
      with (log_dir / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")

    self.logger.log = log


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--motion", type=Path, required=True, help="50Hz training .npz")
  p.add_argument("--name", type=str, required=True, help="Motion name, e.g. wave or walk_turn_right_45")
  p.add_argument("--steps", type=int, default=6001)
  p.add_argument("--num-envs", type=int, default=1024)
  p.add_argument("--history-length", type=int, default=5)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--resume", type=Path)
  default_rdk_model_dir = (
    ROOT.parents[1] / "deploy/rdk_x5_deploy_bundle/models"
    if (ROOT.parents[1] / "deploy/rdk_x5_deploy_bundle").exists()
    else ROOT / "rdk_x5_deploy_bundle/models"
  )
  p.add_argument(
    "--rdk-model-dir",
    type=Path,
    default=default_rdk_model_dir,
  )
  args = p.parse_args()

  torch.set_num_threads(8)
  torch.manual_seed(args.seed)

  tasks_cfg = TasksCfg(
    rdk_motion=RdkMotionTaskCfg(enabled=True, history_frames=args.history_length)
  )
  cfg = SuperMimicRunnerCfg(
    max_iterations=args.steps,
    buffer_size=256,
    actor_obs="proprio",
    history_length=args.history_length,
    dynamics_hidden_dims=(1024, 1024, 1024),
    actor_hidden_dims=(512, 256, 128),
    latent_bc_weight=0.1,
    tasks=tasks_cfg,
    slot_mix={"motion": 0.4, "velocity": 0.0, "rdk_motion": 0.6},
    log_interval=100,
    save_interval=1000,
    run_name=f"rpo_rdk_{args.name}",
  )
  cfg.wm.num_batches = 4
  cfg.wm.batch_size = 1024
  cfg.wm.horizon = 8
  cfg.policy.batch_size = 1024
  cfg.policy.horizon = 16

  env_cfg = rpo_rdk_env_cfg(motion_file=args.motion, play=False)
  env_cfg.seed = args.seed
  env_cfg.commands["motion"].sampling_mode = "external"

  env = create_env(env_cfg, args.num_envs, setup_device("cuda:0"))
  onnx_out = args.rdk_model_dir / f"policy_{args.name}.onnx"
  runner = RdkLocalRunner(
    env,
    cfg,
    f"SuperMimic-RDK-{args.name}",
    device="cuda:0",
    rdk_onnx_out=onnx_out,
    motion_file=str(args.motion.resolve()),
  )
  if args.resume:
    runner._wm.load_bundle(
      torch.load(args.resume / "world_model.pt", weights_only=False)
    )
    runner.policy_learner.actor.load_state_dict(
      torch.load(args.resume / "actor.pt", weights_only=False)
    )
    runner.policy_learner.critic.load_state_dict(
      torch.load(args.resume / "critic.pt", weights_only=False)
    )

  # Keep actor ref before runner.run() closes env
  runner.run()
  export_rdk_motion_onnx(runner.policy_learner.actor, onnx_out)
  # Also copy to run output_dir
  export_rdk_motion_onnx(
    runner.policy_learner.actor, runner.output_dir / f"policy_{args.name}.onnx"
  )
  print(f"[DONE] Saved RDK X5 ONNX -> {onnx_out} (run_dir={runner.output_dir})")


if __name__ == "__main__":
  main()
