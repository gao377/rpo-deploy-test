"""Export a trained SuperMimic MultiEncoderAE actor to single-input ONNX for RDK X5 roboparty_deploy.

Produces an ONNX graph strictly matching roboparty_deploy's C++ InferenceNode contract:
- Single input ``obs`` of shape ``[1, 605]`` (for H=5):
  obs_layouts = "gravity_b:3, ang_vel:3, dof_pos:23, dof_vel:23, last_action:23, motion_command:46"
  frame_stacks = [5]
  obs_stack_orders = ["obs_major"]
- Automatically converts roboparty_deploy's USD joint order & action_scale=0.25
  to/from SuperMimic's URDF joint order & action_scale=0.5 inside the ONNX graph,
  allowing seamless co-existence in beyondmimic.yaml alongside stock policy.onnx!
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

from supermimic.models import MultiEncoderAE
from supermimic.representations import term_major_to_temporal
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.rpo import USD2URDF, rpo_rdk_env_cfg


class RdkMotionDeployOnnx(nn.Module):
  """Single-input ONNX wrapper for roboparty_deploy (RDK X5 ARM64 ONNX Runtime 1.21).

  Input ``obs`` layout (obs_major, frame_stacks=H):
    [gravity_b(3*H), ang_vel(3*H), dof_pos_usd(23*H), dof_vel_usd(23*H),
     last_action_usd(23*H), motion_command_usd(46*H)]
  Output ``actions`` layout:
    [1, 23] in USD joint order, scaled for beyondmimic.yaml action_scale=0.25.
  """

  def __init__(
    self,
    actor: MultiEncoderAE,
    usd2urdf: tuple[int, ...] = USD2URDF,
    train_action_scale: float = 0.5,
    deploy_action_scale: float = 0.25,
  ) -> None:
    super().__init__()
    actor_cpu = copy.deepcopy(actor).cpu().eval()
    self.obs_normalizer = actor_cpu.obs_normalizer
    self.goal_normalizer = actor_cpu.goal_normalizers["rdk_motion"]
    self.encoder = actor_cpu.encoders["rdk_motion"]
    self.decoder = actor_cpu.decoder

    self.H = actor_cpu.history_length
    self.J = 23
    self.term_widths = [3, 3, self.J, self.J, self.J]
    self.proprio_hist_size = self.H * sum(self.term_widths)  # 75 * H = 375
    self.goal_size = self.H * (2 * self.J)  # 46 * H = 230
    self.input_size = self.proprio_hist_size + self.goal_size  # 605

    usd2urdf_list = list(usd2urdf)
    urdf2usd_list = [usd2urdf_list.index(j) for j in range(self.J)]
    self.register_buffer("usd2urdf_idx", torch.tensor(usd2urdf_list, dtype=torch.long))
    self.register_buffer("urdf2usd_idx", torch.tensor(urdf2usd_list, dtype=torch.long))
    self.out_ratio = float(train_action_scale / deploy_action_scale)  # 2.0
    self.in_act_ratio = float(deploy_action_scale / train_action_scale)  # 0.5

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    B = obs.shape[0]
    H = self.H
    J = self.J

    # 1. Unpack term-major proprio history in USD order -> convert joint terms to URDF order
    grav = obs[:, 0 : 3 * H].reshape(B, H, 3)
    ang = obs[:, 3 * H : 6 * H].reshape(B, H, 3)
    dof_pos_usd = obs[:, 6 * H : (6 + J) * H].reshape(B, H, J)
    dof_vel_usd = obs[:, (6 + J) * H : (6 + 2 * J) * H].reshape(B, H, J)
    last_act_usd = obs[:, (6 + 2 * J) * H : (6 + 3 * J) * H].reshape(B, H, J)

    dof_pos_urdf = torch.index_select(dof_pos_usd, -1, self.urdf2usd_idx)
    dof_vel_urdf = torch.index_select(dof_vel_usd, -1, self.urdf2usd_idx)
    last_act_urdf = torch.index_select(last_act_usd, -1, self.urdf2usd_idx) * self.in_act_ratio

    history_urdf = torch.cat(
      [grav, ang, dof_pos_urdf, dof_vel_urdf, last_act_urdf], dim=-1
    )  # (B, H, 75)

    # 2. Unpack motion_command history: (B, H, 2, 23) in USD -> URDF -> (B, H*46)
    mc_usd = obs[:, self.proprio_hist_size :].reshape(B, H, 2, J)
    mc_urdf = torch.index_select(mc_usd, -1, self.urdf2usd_idx).reshape(B, H * 2 * J)

    # 3. Normalize, encode goal -> tanh latent z, decode -> URDF action -> USD action
    history_n = self.obs_normalizer(history_urdf)
    z = torch.tanh(self.encoder(self.goal_normalizer(mc_urdf)))
    act_urdf = self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))
    act_usd = torch.index_select(act_urdf, -1, self.usd2urdf_idx) * self.out_ratio
    return act_usd


def export_rdk_motion_onnx(actor: MultiEncoderAE, output_path: Path) -> Path:
  output_path.parent.mkdir(parents=True, exist_ok=True)
  wrapper = RdkMotionDeployOnnx(actor).cpu().eval()
  dummy = (torch.zeros(1, wrapper.input_size, dtype=torch.float32),)
  torch.onnx.export(
    wrapper,
    dummy,
    str(output_path),
    export_params=True,
    opset_version=17,
    input_names=["obs"],
    output_names=["actions"],
    dynamic_axes={},
    dynamo=False,
  )
  return output_path


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--run", type=Path, required=True)
  p.add_argument("--motion", type=Path, required=True)
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()

  cfg = load_runner_cfg(json.loads((args.run / "run_config.json").read_text()))
  ecfg = rpo_rdk_env_cfg(motion_file=args.motion, play=True)
  env = create_env(ecfg, 1, setup_device("cuda:0"))
  wm = build_world_model(cfg, env, "cuda:0")
  actor = build_actor(cfg, wm, "cuda:0")
  actor.load_state_dict(
    torch.load(args.run / "actor.pt", map_location="cuda:0", weights_only=False)
  )
  actor.eval()
  out = export_rdk_motion_onnx(actor, args.output)
  env.close()
  print(f"[OK] Exported RDK X5 single-input ONNX -> {out}")


if __name__ == "__main__":
  main()
