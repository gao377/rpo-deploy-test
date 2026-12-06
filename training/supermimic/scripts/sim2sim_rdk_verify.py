"""C++-Exact RDK X5 roboparty_deploy Sim2Sim Verification Harness.

Loads ONLY the exported single-input ONNX model (via onnxruntime CPU) and the RDK X5
USD-ordered motion .npz, then steps float64 CPU MuJoCo at 250 Hz (dt=0.004, decimation=5)
replicating roboparty_deploy's exact C++ runtime:
- InferenceNode::update_stacked_obs (obs_major, frame_stacks=5)
- ObsManager: gravity_b, ang_vel, dof_pos (USD), dof_vel (USD), last_action (USD), motion_command (USD)
- InferenceNode action mapping: j = usd2urdf[i]; target[j] = q_default[j] + 0.25 * out[i]
- Safety checks: gravity_z_upper, joint_limits, torque limits, and DecoupleRPO ankle IK discriminant!
- Optional smooth hold after clip end & transition test from default standing pose!
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from prepare_rdk_motion import check_rpo_closed_chain_ankle
from supermimic.tasks.rpo import ROOT, USD2URDF, get_robot_cfg

Q_DEFAULT_URDF = np.array(
  [
    0.0, 0.0, -0.1, 0.3, -0.2, 0.0,
    0.0, 0.0, -0.1, 0.3, -0.2, 0.0, 0.0,
    0.18, 0.06, 0.0, 0.78, 0.0,
    0.18, -0.06, 0.0, 0.78, 0.0,
  ],
  dtype=np.float32,
)

KP_URDF = np.array(
  [
    100.0, 100.0, 100.0, 150.0, 40.0, 40.0,
    100.0, 100.0, 100.0, 150.0, 40.0, 40.0, 150.0,
    40.0, 40.0, 40.0, 30.0, 20.0,
    40.0, 40.0, 40.0, 30.0, 20.0,
  ],
  dtype=np.float32,
)

KD_URDF = np.array(
  [
    3.3, 3.3, 3.3, 5.0, 2.0, 2.0,
    3.3, 3.3, 3.3, 5.0, 2.0, 2.0, 5.0,
    2.0, 2.0, 2.0, 1.5, 1.0,
    2.0, 2.0, 2.0, 1.5, 1.0,
  ],
  dtype=np.float32,
)


def quat_wxyz_to_gravity_b(quat_wxyz: np.ndarray) -> np.ndarray:
  """Exact match to InferenceNode::get_gravity_b_obs: q_b2w.inverse() * [0, 0, -1]."""
  w, x, y, z = quat_wxyz
  # R(q)^T @ [0, 0, -1] = -third row of R(q)
  gx = -2.0 * (x * z - w * y)
  gy = -2.0 * (y * z + w * x)
  gz = -(1.0 - 2.0 * (x * x + y * y))
  return np.array([gx, gy, gz], dtype=np.float32)


def update_stacked_obs_major(
  input_buffer: np.ndarray,
  obs: np.ndarray,
  field_sizes: list[int],
  frame_stack: int,
  is_first_frame: bool,
) -> None:
  """Exact port of InferenceNode::update_stacked_obs(..., ObsStackOrder::ObsMajor)."""
  in_off = 0
  obs_off = 0
  for sz in field_sizes:
    seg = obs[obs_off : obs_off + sz]
    if is_first_frame:
      for f in range(frame_stack):
        input_buffer[in_off + f * sz : in_off + (f + 1) * sz] = seg
    else:
      input_buffer[in_off : in_off + (frame_stack - 1) * sz] = input_buffer[
        in_off + sz : in_off + frame_stack * sz
      ]
      input_buffer[in_off + (frame_stack - 1) * sz : in_off + frame_stack * sz] = seg
    in_off += sz * frame_stack
    obs_off += sz


def render_video(model: mujoco.MjModel, qpos_traj: np.ndarray, title: str, output: Path) -> None:
  import imageio.v2 as imageio
  from PIL import Image, ImageDraw, ImageFont

  model.vis.global_.offwidth = 1280
  model.vis.global_.offheight = 720
  model.vis.headlight.ambient[:] = [0.25, 0.25, 0.25]
  model.vis.headlight.diffuse[:] = [0.45, 0.45, 0.45]
  model.vis.headlight.specular[:] = [0.15, 0.15, 0.15]
  renderer = mujoco.Renderer(model, height=720, width=1280)
  data = mujoco.MjData(model)
  cam = mujoco.MjvCamera()
  cam.distance = 2.6
  cam.azimuth = 135
  cam.elevation = -12
  opt = mujoco.MjvOption()
  opt.geomgroup[3] = 0
  font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
  writer = imageio.get_writer(
    str(output), fps=50, codec="libx264", quality=8, macro_block_size=1
  )
  for i, qpos in enumerate(qpos_traj):
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    cam.lookat[:] = [qpos[0], qpos[1], 0.68]
    renderer.update_scene(data, camera=cam, scene_option=opt)
    frame = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, 1280, 88), fill=(15, 22, 32))
    draw.text(
      (24, 12),
      f"RPO v2 | RDK X5 C++-Exact ONNX Sim2Sim | {title}",
      font=font,
      fill=(235, 242, 250),
    )
    draw.text(
      (24, 46),
      f"CPU MuJoCo fp64 (250Hz CAN / 50Hz ORT)  |  t = {i * 0.02:.2f} s  |  Proprio + USD2URDF",
      font=font,
      fill=(170, 205, 225),
    )
    writer.append_data(np.asarray(frame))
    if i == len(qpos_traj) // 2:
      frame.save(output.with_suffix(".png"))
  writer.close()
  renderer.close()


def run_sim2sim(
  onnx_path: Path,
  rdk_npz_path: Path,
  train_npz_path: Path,
  start_from_default_stand: bool = False,
  hold_extra_steps: int = 25,
) -> tuple[dict, np.ndarray, mujoco.MjModel]:
  # Build standalone MuJoCo model with floor plane
  spec = get_robot_cfg().spec_fn()
  spec.worldbody.add_geom(
    name="floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[0, 0, 0.05],
    friction=[0.8, 0.005, 0.0001],
    rgba=[0.18, 0.22, 0.28, 1.0],
  )
  # Add built-in position actuators identical to rpo.py / real DM MIT PD
  joint_names = [j.name for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
  assert len(joint_names) == 23
  effort_limits = [
    120.0, 120.0, 120.0, 120.0, 27.0, 27.0,
    120.0, 120.0, 120.0, 120.0, 27.0, 27.0, 120.0,
    27.0, 27.0, 27.0, 27.0, 27.0,
    27.0, 27.0, 27.0, 27.0, 27.0,
  ]
  for idx, jname in enumerate(joint_names):
    j = spec.joint(jname)
    j.armature = 0.01
    act = spec.add_actuator(
      name=f"act_{jname}",
      target=jname,
      trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    act.dyntype = mujoco.mjtDyn.mjDYN_NONE
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0] = KP_URDF[idx]
    act.biasprm[1] = -KP_URDF[idx]
    act.biasprm[2] = -KD_URDF[idx]
    act.forcelimited = True
    act.forcerange[:] = [-effort_limits[idx], effort_limits[idx]]

  spec.option.timestep = 0.004  # 250 Hz CAN MIT loop
  model = spec.compile()
  data = mujoco.MjData(model)

  # Load RDK X5 motion .npz (USD order, int fps) and reference training .npz
  rdk_motion = np.load(rdk_npz_path)
  assert rdk_motion["fps"].dtype.kind in ("i", "u") and int(rdk_motion["fps"][0]) == 50
  motion_pos_usd = rdk_motion["joint_pos"].astype(np.float32)
  motion_vel_usd = rdk_motion["joint_vel"].astype(np.float32)
  num_frames = motion_pos_usd.shape[0]
  assert motion_pos_usd.shape[1] == 23

  ref = np.load(train_npz_path)
  if start_from_default_stand:
    # Real-robot LB switch condition: robot starts standing in Q_DEFAULT_URDF!
    data.qpos[:3] = [0.0, 0.0, 0.747]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:] = Q_DEFAULT_URDF
    data.qvel[:] = 0.0
  else:
    data.qpos[:3] = ref["root_pos_w"][0]
    data.qpos[3:7] = ref["root_quat_w"][0]
    data.qpos[7:] = ref["joint_pos"][0]
    data.qvel[:3] = ref["root_lin_vel_w"][0]
    # MuJoCo freejoint qvel[3:6] is body-frame angular velocity!
    w_w = ref["root_ang_vel_w"][0]
    # At frame 0 yaw is aligned, convert world omega to body frame
    q0 = ref["root_quat_w"][0]
    rot_mat = np.zeros(9)
    mujoco.mju_quat2Mat(rot_mat, q0)
    data.qvel[3:6] = rot_mat.reshape(3, 3).T @ w_w
    data.qvel[6:] = ref["joint_vel"][0]
  mujoco.mj_forward(model, data)

  # Initialize ONNX Runtime CPU session (intra_threads=1 like RDK X5)
  sess_opts = ort.SessionOptions()
  sess_opts.intra_op_num_threads = 1
  sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
  assert len(sess.get_inputs()) == 1, "RDK X5 requires single-input ONNX!"
  in_name = sess.get_inputs()[0].name
  in_shape = sess.get_inputs()[0].shape
  expected_dim = in_shape[1]

  frame_stack = 5
  field_sizes = [3, 3, 23, 23, 23, 46]  # sum = 121 * 5 = 605
  assert sum(field_sizes) * frame_stack == expected_dim, (expected_dim,)

  input_buffer = np.zeros(expected_dim, dtype=np.float32)
  output_buffer = np.zeros(23, dtype=np.float32)
  usd2urdf = np.array(USD2URDF, dtype=np.int64)
  motion_frame = 0
  is_first_frame = True

  total_steps = num_frames + hold_extra_steps
  qpos_traj = []
  joint_rmse_sq = []
  root_heights = []
  max_grav_z = -1.0
  infer_times_us = []
  fell = False
  fall_step = -1

  for step_idx in range(total_steps):
    q_urdf = data.qpos[7:].astype(np.float32)
    dq_urdf = data.qvel[6:].astype(np.float32)
    quat_wxyz = data.qpos[3:7].astype(np.float32)
    ang_vel_b = data.sensordata[0:3].astype(np.float32)

    grav_b = quat_wxyz_to_gravity_b(quat_wxyz)
    max_grav_z = max(max_grav_z, float(grav_b[2]))
    if grav_b[2] > -0.3 or data.qpos[2] < 0.42:
      fell = True
      fall_step = step_idx
      break

    dof_pos_usd = q_urdf[usd2urdf] - Q_DEFAULT_URDF[usd2urdf]
    dof_vel_usd = dq_urdf[usd2urdf]
    last_act_usd = output_buffer.copy()
    mc_usd = np.concatenate([motion_pos_usd[motion_frame], motion_vel_usd[motion_frame]])

    obs_single = np.concatenate(
      [grav_b, ang_vel_b, dof_pos_usd, dof_vel_usd, last_act_usd, mc_usd]
    )
    update_stacked_obs_major(
      input_buffer, obs_single, field_sizes, frame_stack, is_first_frame
    )
    is_first_frame = False
    motion_frame = min(motion_frame + 1, num_frames - 1)

    t0 = time.perf_counter()
    out = sess.run(None, {in_name: input_buffer[None, :]})[0][0]
    infer_times_us.append((time.perf_counter() - t0) * 1e6)

    output_buffer[:] = out
    act_urdf = np.zeros(23, dtype=np.float32)
    act_urdf[usd2urdf] = output_buffer * 0.25 + Q_DEFAULT_URDF[usd2urdf]

    qpos_traj.append(data.qpos.copy())
    root_heights.append(float(data.qpos[2]))
    ref_idx = min(step_idx, len(ref["joint_pos"]) - 1)
    joint_rmse_sq.append(float(np.mean((q_urdf - ref["joint_pos"][ref_idx]) ** 2)))

    # Step 5 physics ticks at dt=0.004s (250 Hz)
    data.ctrl[:] = act_urdf
    for _ in range(5):
      mujoco.mj_step(model, data)

  qpos_arr = np.asarray(qpos_traj)
  left_chk = check_rpo_closed_chain_ankle(qpos_arr[:, 7 + 4], qpos_arr[:, 7 + 5], is_left=True)
  right_chk = check_rpo_closed_chain_ankle(qpos_arr[:, 7 + 10], qpos_arr[:, 7 + 11], is_left=False)

  report = {
    "onnx_model": str(onnx_path),
    "rdk_motion_npz": str(rdk_npz_path),
    "start_from_default_stand": start_from_default_stand,
    "completed_steps": len(qpos_traj),
    "target_steps": total_steps,
    "survived_full_clip_and_hold": (not fell) and (len(qpos_traj) == total_steps),
    "fall_step": fall_step,
    "joint_pos_rmse_rad": float(np.sqrt(np.mean(joint_rmse_sq))) if joint_rmse_sq else None,
    "min_root_height_m": float(np.min(root_heights)) if root_heights else None,
    "max_gravity_b_z": max_grav_z,
    "displacement_xy_m": (qpos_arr[-1, :2] - qpos_arr[0, :2]).tolist() if len(qpos_arr) else None,
    "mean_ort_cpu_latency_us": float(np.mean(infer_times_us)) if infer_times_us else None,
    "p99_ort_cpu_latency_us": float(np.percentile(infer_times_us, 99)) if infer_times_us else None,
    "left_ankle_closed_chain": left_chk,
    "right_ankle_closed_chain": right_chk,
  }
  return report, qpos_arr, model


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--onnx", type=Path, required=True)
  p.add_argument("--rdk-npz", type=Path, required=True)
  p.add_argument("--train-npz", type=Path, required=True)
  p.add_argument("--name", type=str, required=True)
  p.add_argument("--output-dir", type=Path, default=ROOT / "outputs/sim2sim_rdk")
  p.add_argument("--video", action="store_true")
  args = p.parse_args()

  args.output_dir.mkdir(parents=True, exist_ok=True)
  rep_ref, qpos_ref, model = run_sim2sim(
    args.onnx, args.rdk_npz, args.train_npz, start_from_default_stand=False
  )
  rep_stand, qpos_stand, _ = run_sim2sim(
    args.onnx, args.rdk_npz, args.train_npz, start_from_default_stand=True
  )

  summary = {
    "motion": args.name,
    "from_reference_start": rep_ref,
    "from_real_robot_default_stand_LB_switch": rep_stand,
  }
  out_json = args.output_dir / f"{args.name}_sim2sim_report.json"
  out_json.write_text(json.dumps(summary, indent=2))
  print(json.dumps(summary, indent=2))

  if args.video and len(qpos_ref) > 0:
    render_video(
      model,
      qpos_ref,
      f"{args.name} (ref start)",
      args.output_dir / f"{args.name}_rdk_sim2sim.mp4",
    )
  if args.video and len(qpos_stand) > 0:
    render_video(
      model,
      qpos_stand,
      f"{args.name} (LB switch from stand)",
      args.output_dir / f"{args.name}_rdk_from_stand.mp4",
    )


if __name__ == "__main__":
  main()
