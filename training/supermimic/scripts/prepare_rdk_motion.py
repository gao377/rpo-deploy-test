"""Convert RPO .pkl (rpo_amp) or .npz (rpo_bm / roboparty_inference) motions into:
1) data/<name>.npz: 50 Hz mjlab/SuperMimic training clip (URDF joint order, wxyz root quat)
2) rdk_x5_deploy_bundle/motions/<name>.npz: 50 Hz roboparty_deploy RDK X5 clip (USD joint order, int64 fps)
Also verifies RPO closed-chain ankle IK (DecoupleRPO) across all frames.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]

USD2URDF = [
  0, 6, 12, 1, 7, 13, 18, 2, 8, 14, 19, 3, 9, 15, 20, 4, 10, 16, 21, 5, 11, 17, 22
]

SOURCE_USD_NAMES = (
  "left_thigh_yaw_joint", "right_thigh_yaw_joint", "torso_joint",
  "left_thigh_roll_joint", "right_thigh_roll_joint",
  "left_arm_pitch_joint", "right_arm_pitch_joint",
  "left_thigh_pitch_joint", "right_thigh_pitch_joint",
  "left_arm_roll_joint", "right_arm_roll_joint",
  "left_knee_joint", "right_knee_joint", "left_arm_yaw_joint", "right_arm_yaw_joint",
  "left_ankle_pitch_joint", "right_ankle_pitch_joint",
  "left_elbow_pitch_joint", "right_elbow_pitch_joint",
  "left_ankle_roll_joint", "right_ankle_roll_joint",
  "left_elbow_yaw_joint", "right_elbow_yaw_joint",
)

Q_DEFAULT_URDF = np.array(
  [
    0.0, 0.0, -0.1, 0.3, -0.2, 0.0,
    0.0, 0.0, -0.1, 0.3, -0.2, 0.0, 0.0,
    0.18, 0.06, 0.0, 0.78, 0.0,
    0.18, -0.06, 0.0, 0.78, 0.0,
  ],
  dtype=np.float64,
)


def quintic_blend(n: int) -> np.ndarray:
  """C2-continuous quintic ramp s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5 on [0, 1]."""
  tau = np.linspace(0.0, 1.0, n, dtype=np.float64)
  return 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5


def check_rpo_closed_chain_ankle(q_pitch: np.ndarray, q_roll: np.ndarray, is_left: bool) -> dict:
  """Exact port of DecoupleRPO::inverse_kinematics discriminant & angle check."""
  l_bar = 20.0
  l_spacing = 42.35 if is_left else -42.35
  links = [
    (180.0, np.array([0.0, l_spacing, 180.0]), np.array([-20.0, l_spacing, 0.0])),
    (110.0, np.array([0.0, l_spacing, 110.0]), np.array([20.0, l_spacing, 0.0])),
  ]
  cp, sp = np.cos(q_pitch), np.sin(q_pitch)
  cr, sr = np.cos(q_roll), np.sin(q_roll)
  min_disc = float("inf")
  max_theta = 0.0
  neg_count = 0
  for l_rod, r_a, r_c0 in links:
    # x_rot = R_y(pitch) @ R_x(roll) applied to r_c0 = [cx, cy, 0]
    cx, cy, _ = r_c0
    rc_x = cp * cx + sp * sr * cy
    rc_y = cr * cy
    rc_z = -sp * cx + cp * sr * cy
    dx = rc_x - r_a[0]
    dy = rc_y - r_a[1]
    dz = rc_z - r_a[2]
    a = dx
    b = -dz
    norm_sq = dx * dx + dy * dy + dz * dz
    c = (l_rod * l_rod - l_bar * l_bar - norm_sq) / (2.0 * l_bar)
    ab_sq = a * a + b * b
    disc = b * b * c * c - ab_sq * (c * c - a * a)
    min_disc = min(min_disc, float(np.min(disc)))
    neg_count += int(np.sum(disc < 0.0))
    disc_clamped = np.maximum(disc, 0.0)
    arg = np.clip((b * c + np.sqrt(disc_clamped)) / ab_sq, -1.0, 1.0)
    theta = np.where(a < 0.0, np.arcsin(arg), -np.arcsin(arg))
    max_theta = max(max_theta, float(np.max(np.abs(theta))))
  return {
    "min_discriminant": min_disc,
    "negative_discriminant_frames": neg_count,
    "max_motor_theta_rad": max_theta,
  }


def get_urdf_joint_names() -> list[str]:
  robot = ET.parse(ROOT / "assets/rpo/urdf/rpo.urdf").getroot()
  return [j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed"]


def convert_motion(
  source: Path, train_out: Path, rdk_out: Path, stand_transition_s: float = 0.0
) -> dict:
  urdf_names = get_urdf_joint_names()
  assert [urdf_names[j] for j in USD2URDF] == list(SOURCE_USD_NAMES)

  if source.suffix == ".pkl":
    d = pickle.load(source.open("rb"))
    source_names = list(d.get("joint_names", SOURCE_USD_NAMES))
    fps = float(d["fps"])
    raw_q_urdf = np.asarray(d["dof_pos"], dtype=np.float64)[
      :, [source_names.index(n) for n in urdf_names]
    ]
    raw_root_pos = np.asarray(d["root_pos"], dtype=np.float64)
    # RoboLab AMP .pkl stores wxyz root_rot; scipy Rotation.from_quat expects xyzw.
    raw_quat_xyzw = np.asarray(d["root_rot"], dtype=np.float64)[:, [1, 2, 3, 0]]
  elif source.suffix == ".npz":
    d = np.load(source, allow_pickle=True)
    fps = float(np.asarray(d["fps"]).ravel()[0])
    if "joint_names" in d.files:
      source_names = [str(x) for x in d["joint_names"].tolist()]
      raw_q_urdf = np.asarray(d["joint_pos"], dtype=np.float64)[
        :, [source_names.index(n) for n in urdf_names]
      ]
    else:
      # Roboparty BeyondMimic / deploy .npz uses USD joint order
      source_names = list(SOURCE_USD_NAMES)
      urdf2usd = [source_names.index(n) for n in urdf_names]
      raw_q_urdf = np.asarray(d["joint_pos"], dtype=np.float64)[:, urdf2usd]
    if "root_pos_w" in d.files:
      raw_root_pos = np.asarray(d["root_pos_w"], dtype=np.float64)
      wxyz = np.asarray(d["root_quat_w"], dtype=np.float64)
    else:
      raw_root_pos = np.asarray(d["body_pos_w"][:, 0, :], dtype=np.float64)
      wxyz = np.asarray(d["body_quat_w"][:, 0, :], dtype=np.float64)
    raw_quat_xyzw = wxyz[:, [1, 2, 3, 0]]
  else:
    raise ValueError(f"Unsupported motion file format: {source}")

  t = np.arange(len(raw_root_pos), dtype=np.float64) / fps
  target_t = np.arange(int(round(t[-1] * 50.0)) + 1, dtype=np.float64) / 50.0
  # Clamp floating rounding at right endpoint
  target_t = np.minimum(target_t, t[-1])

  q_urdf = np.stack(
    [np.interp(target_t, t, raw_q_urdf[:, i]) for i in range(len(urdf_names))],
    axis=1,
  )
  root_pos = np.stack(
    [np.interp(target_t, t, raw_root_pos[:, i]) for i in range(3)],
    axis=1,
  )
  rotations = Slerp(t, Rotation.from_quat(raw_quat_xyzw))(target_t)

  # Align start XY to (0, 0) and initial yaw to +X
  yaw0 = rotations[0].as_euler("xyz")[2]
  align = Rotation.from_euler("z", -yaw0)
  root_pos[:, :2] -= root_pos[0, :2]
  root_pos = align.apply(root_pos)
  rotations = align * rotations

  if stand_transition_s > 0.0:
    n_tr = max(5, int(round(stand_transition_s * 50.0)))
    hold_n = 10  # 0.2 s stationary pad at start & end
    s_in = quintic_blend(n_tr)[:, None]
    s_out = quintic_blend(n_tr)[:, None]

    # Entry: Q_DEFAULT_URDF at [0, 0, 0.747], identity yaw -> clip frame 0
    p_start = np.array([0.0, 0.0, 0.747], dtype=np.float64)
    q_in = (1.0 - s_in) * Q_DEFAULT_URDF[None, :] + s_in * q_urdf[0:1, :]
    p_in = (1.0 - s_in) * p_start[None, :] + s_in * root_pos[0:1, :]
    r_id = Rotation.from_quat([0.0, 0.0, 0.0, 1.0])
    r_in = Slerp([0.0, 1.0], Rotation.concatenate([r_id, rotations[0]]))(
      quintic_blend(n_tr)
    )

    # Exit: clip last frame -> Q_DEFAULT_URDF at [end_x, end_y, 0.747], keeping final yaw
    end_yaw = rotations[-1].as_euler("xyz")[2]
    r_end_upright = Rotation.from_euler("z", end_yaw)
    p_end = np.array([root_pos[-1, 0], root_pos[-1, 1], 0.747], dtype=np.float64)
    q_out = (1.0 - s_out) * q_urdf[-1:, :] + s_out * Q_DEFAULT_URDF[None, :]
    p_out = (1.0 - s_out) * root_pos[-1:, :] + s_out * p_end[None, :]
    r_out = Slerp([0.0, 1.0], Rotation.concatenate([rotations[-1], r_end_upright]))(
      quintic_blend(n_tr)
    )

    q_urdf = np.concatenate(
      [
        np.repeat(Q_DEFAULT_URDF[None, :], hold_n, axis=0),
        q_in[1:-1],
        q_urdf,
        q_out[1:-1],
        np.repeat(Q_DEFAULT_URDF[None, :], hold_n, axis=0),
      ],
      axis=0,
    )
    root_pos = np.concatenate(
      [
        np.repeat(p_start[None, :], hold_n, axis=0),
        p_in[1:-1],
        root_pos,
        p_out[1:-1],
        np.repeat(p_end[None, :], hold_n, axis=0),
      ],
      axis=0,
    )
    rotations = Rotation.concatenate(
      [
        Rotation.concatenate([r_id] * hold_n),
        r_in[1:-1],
        rotations,
        r_out[1:-1],
        Rotation.concatenate([r_end_upright] * hold_n),
      ]
    )
    target_t = np.arange(len(q_urdf), dtype=np.float64) / 50.0

  before = np.maximum(np.arange(len(target_t)) - 1, 0)
  after = np.minimum(np.arange(len(target_t)) + 1, len(target_t) - 1)
  dt_span = np.maximum(target_t[after] - target_t[before], 1e-6)[:, None]
  omega = (rotations[after] * rotations[before].inv()).as_rotvec() / dt_span
  dq_urdf = np.gradient(q_urdf, 0.02, axis=0)

  # Closed-chain ankle check (left=[4,5], right=[10,11] in URDF order)
  left_ankle_chk = check_rpo_closed_chain_ankle(q_urdf[:, 4], q_urdf[:, 5], is_left=True)
  right_ankle_chk = check_rpo_closed_chain_ankle(q_urdf[:, 10], q_urdf[:, 11], is_left=False)

  train_payload = dict(
    fps=np.array(50.0, dtype=np.float32),
    joint_names=np.array(urdf_names),
    joint_pos=q_urdf.astype(np.float32),
    joint_vel=dq_urdf.astype(np.float32),
    root_pos_w=root_pos.astype(np.float32),
    root_quat_w=rotations.as_quat()[:, [3, 0, 1, 2]].astype(np.float32),
    root_lin_vel_w=np.gradient(root_pos, 0.02, axis=0).astype(np.float32),
    root_ang_vel_w=omega.astype(np.float32),
  )
  assert all(
    np.isfinite(v).all() for v in train_payload.values() if v.dtype.kind == "f"
  )
  train_out.parent.mkdir(parents=True, exist_ok=True)
  np.savez(train_out, **train_payload)

  # RDK X5 roboparty_deploy MotionLoader format:
  # - fps MUST be int (MotionLoader reads *fps_arr.data<int>())
  # - joint_pos / joint_vel in USD order matching beyondmimic.yaml usd2urdf
  q_usd = q_urdf[:, USD2URDF].astype(np.float32)
  dq_usd = dq_urdf[:, USD2URDF].astype(np.float32)
  rdk_out.parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    rdk_out,
    fps=np.array([50], dtype=np.int64),
    joint_pos=q_usd,
    joint_vel=dq_usd,
  )

  meta = {
    "source": str(source),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "train_npz": str(train_out),
    "rdk_deploy_npz": str(rdk_out),
    "fps": 50,
    "frames": int(len(target_t)),
    "seconds": float(target_t[-1]),
    "displacement_m": [float(x) for x in root_pos[-1]],
    "left_ankle_closed_chain": left_ankle_chk,
    "right_ankle_closed_chain": right_ankle_chk,
  }
  train_out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
  return meta


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--source", type=Path, required=True)
  p.add_argument("--name", type=str, required=True)
  p.add_argument("--train-dir", type=Path, default=ROOT / "data")
  default_rdk_dir = (
    ROOT.parents[1] / "deploy/rdk_x5_deploy_bundle/motions"
    if (ROOT.parents[1] / "deploy/rdk_x5_deploy_bundle").exists()
    else ROOT / "rdk_x5_deploy_bundle/motions"
  )
  p.add_argument(
    "--rdk-dir", type=Path, default=default_rdk_dir
  )
  p.add_argument(
    "--stand-transition",
    type=float,
    default=0.0,
    help="Seconds of C2 quintic entry/exit blend to Q_DEFAULT_URDF for shock-free LB switch",
  )
  args = p.parse_args()
  meta = convert_motion(
    args.source,
    args.train_dir / f"{args.name}.npz",
    args.rdk_dir / f"{args.name}.npz",
    stand_transition_s=args.stand_transition,
  )
  print(json.dumps(meta, indent=2))


if __name__ == "__main__":
  main()
