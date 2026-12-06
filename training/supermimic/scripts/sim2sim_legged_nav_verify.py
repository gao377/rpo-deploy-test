"""Closed-Loop 250 Hz C++-Exact MuJoCo Sim2Sim Verification for RPO v2 Scheme 1 Navigation.

Architecture under test (strictly blind to ground-truth MuJoCo qpos[:2] and qvel[:3]):
  250 Hz CPU MuJoCo FP64 (RPO 23-DoF + MIT PD)
    -> 50 Hz simulated HiPNUC HI14 IMU (bias + noise) & encoder/torque state
    -> LeggedInertialEKF (15-state contact-aided EKF -> /odom)
    -> SE2LocalPlanner (waypoint FSM + circular obstacle avoidance -> /cmd_vel)
    -> policy.onnx via ORT CPU (frame_major x 10 stack -> 780 dims -> 23 joints)

In parallel, integrates a pure-IMU strapdown estimator on the identical IMU stream
(using the same initial position/velocity but no legged kinematics) to quantify drift.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[3]
LEGGED_NAV_ROOT = REPO_ROOT / "deploy/roboparty_deploy/src/legged_nav"
SUPERMIMIC_SCRIPTS = Path(__file__).resolve().parent
SUPERMIMIC_SRC = REPO_ROOT / "training/supermimic/src"

for p in (str(LEGGED_NAV_ROOT), str(SUPERMIMIC_SCRIPTS), str(SUPERMIMIC_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from prepare_rdk_motion import check_rpo_closed_chain_ankle  # noqa: E402
from roboparty_legged_nav.kinematics import quat_wxyz_to_rpy, wrap_to_pi  # noqa: E402
from roboparty_legged_nav.odometry_ekf import EKFConfig, LeggedInertialEKF  # noqa: E402
from roboparty_legged_nav.se2_local_planner import (  # noqa: E402
    CircularObstacle,
    PlannerConfig,
    PlannerState,
    SE2LocalPlanner,
    Waypoint,
)
from supermimic.tasks.rpo import USD2URDF, get_robot_cfg  # noqa: E402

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
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return np.array([gx, gy, gz], dtype=np.float32)


def update_stacked_obs_frame_major(
    input_buffer: np.ndarray,
    obs: np.ndarray,
    obs_num: int,
    frame_stack: int,
    is_first_frame: bool,
) -> None:
    """Exact port of InferenceNode::update_obs_history(..., FrameMajor)."""
    if is_first_frame:
        for frame in range(frame_stack):
            input_buffer[frame * obs_num : (frame + 1) * obs_num] = obs
        return
    input_buffer[: (frame_stack - 1) * obs_num] = input_buffer[obs_num : frame_stack * obs_num]
    input_buffer[(frame_stack - 1) * obs_num : frame_stack * obs_num] = obs


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Quaternion [w, x, y, z] -> 3x3 SO(3)."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def perturb_quat_wxyz(q_wxyz: np.ndarray, noise_rad: np.ndarray) -> np.ndarray:
    """Apply small body-frame Euler perturbation [rx, ry, rz] to a wxyz quaternion."""
    half = 0.5 * noise_rad
    dq = np.array([1.0, half[0], half[1], half[2]], dtype=np.float64)
    dq /= np.linalg.norm(dq)
    w1, x1, y1, z1 = q_wxyz
    w2, x2, y2, z2 = dq
    q = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    return q / np.linalg.norm(q)


def build_mujoco_model(obstacles: list[CircularObstacle]) -> mujoco.MjModel:
    spec = get_robot_cfg().spec_fn()
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        friction=[0.85, 0.005, 0.0001],
        rgba=[0.18, 0.22, 0.28, 1.0],
    )
    # Add visual cylinder markers for virtual circular obstacles (contype=0 so purely visual HUD)
    for idx, obs in enumerate(obstacles):
        spec.worldbody.add_geom(
            name=f"virtual_obs_{idx}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[obs.x, obs.y, 0.25],
            size=[obs.radius, 0.25, 0.0],
            contype=0,
            conaffinity=0,
            rgba=[0.92, 0.35, 0.25, 0.45],
        )

    # Add accelerometer sensor on the existing imu site
    spec.add_sensor(
        name="imu_acc",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="imu",
    )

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

    spec.option.timestep = 0.004  # 250 Hz
    return spec.compile()


def render_comparison_video_and_plot(
    model: mujoco.MjModel,
    logs: dict[str, np.ndarray],
    waypoints: list[Waypoint],
    obstacles: list[CircularObstacle],
    summary: dict,
    video_path: Path,
    plot_path: Path,
) -> None:
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageFont

    qpos_traj = logs["qpos"]
    gt_xy = logs["gt_xy"]
    ekf_xy = logs["ekf_xy"]
    pure_xy = logs["pure_xy"]
    cmd_hist = logs["cmd_vel"]
    states = logs["states"]

    # 1. Generate high-res matplotlib summary plot first
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=160)
    ax0, ax1 = axes
    ax0.plot(gt_xy[:, 0], gt_xy[:, 1], label="Ground Truth (MuJoCo)", color="#0ea5e9", lw=2.5)
    ax0.plot(ekf_xy[:, 0], ekf_xy[:, 1], "--", label="Legged-Inertial EKF (15-state)", color="#10b981", lw=2.2)
    ax0.plot(pure_xy[:, 0], pure_xy[:, 1], ":", label="Pure-IMU Double Integration", color="#ef4444", lw=1.8, alpha=0.8)
    for idx, wp in enumerate(waypoints):
        ax0.scatter([wp.x], [wp.y], marker="*", s=160, color="#f59e0b", zorder=5,
                    label="Waypoints" if idx == 0 else None)
        ax0.annotate(f"WP{idx+1}", (wp.x + 0.06, wp.y + 0.06), fontsize=9, fontweight="bold")
    for idx, obs in enumerate(obstacles):
        circ = plt.Circle((obs.x, obs.y), obs.radius, color="#ef4444", alpha=0.35, label="Obstacle" if idx == 0 else None)
        marg = plt.Circle((obs.x, obs.y), obs.radius + obs.margin, color="#ef4444", fill=False, ls="--", lw=1.2)
        ax0.add_patch(circ)
        ax0.add_patch(marg)
    ax0.set_aspect("equal", "box")
    ax0.grid(True, alpha=0.3)
    ax0.set_title("SE(2) Closed-Loop Trajectory (Planner Blind to GT)")
    ax0.set_xlabel("World X (m)")
    ax0.set_ylabel("World Y (m)")
    ax0.legend(loc="best", fontsize=8.5)

    t_axis = np.arange(len(gt_xy)) * 0.02
    ekf_err = np.linalg.norm(ekf_xy - gt_xy, axis=1)
    pure_err = np.linalg.norm(pure_xy - gt_xy, axis=1)
    ax1.plot(t_axis, ekf_err, label="Legged-EKF 2D Error (m)", color="#10b981", lw=2.2)
    ax1.plot(t_axis, pure_err, label="Pure-IMU Drift Error (m)", color="#ef4444", lw=1.8)
    ax1.set_yscale("log")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.set_title(
        f"Odometry Error Over Time (Path={summary['gt_path_length_m']:.2f} m, "
        f"EKF Drift={summary['ekf_drift_ratio_pct']:.2f}%)"
    )
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("2D Position Error (m, log scale)")
    ax1.legend(loc="best", fontsize=9)
    plt.tight_layout()
    fig.savefig(str(plot_path))
    plt.close(fig)

    # 2. Render 720p video with 3D chase camera + live 2D top-down minimap inset
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    model.vis.headlight.ambient[:] = [0.28, 0.28, 0.28]
    model.vis.headlight.diffuse[:] = [0.5, 0.5, 0.5]
    model.vis.headlight.specular[:] = [0.15, 0.15, 0.15]
    renderer = mujoco.Renderer(model, height=720, width=1280)
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.distance = 3.2
    cam.azimuth = 140
    cam.elevation = -22
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)
    font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)

    # Compute minimap bounding box
    all_pts = [gt_xy, ekf_xy]
    for wp in waypoints:
        all_pts.append(np.array([[wp.x, wp.y]]))
    cat = np.vstack(all_pts)
    x_min, y_min = cat.min(axis=0) - 0.5
    x_max, y_max = cat.max(axis=0) + 0.5
    span = max(x_max - x_min, y_max - y_min, 1.5)
    cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    map_x0, map_y0, map_size = 950, 105, 305

    def world_to_px(xy: np.ndarray) -> tuple[int, int]:
        u = map_x0 + int(((xy[0] - cx) / span + 0.5) * map_size)
        v = map_y0 + int((0.5 - (xy[1] - cy) / span) * map_size)
        return u, v

    writer = imageio.get_writer(
        str(video_path), fps=50, codec="libx264", quality=8, macro_block_size=1
    )
    for i, qpos in enumerate(qpos_traj):
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        cam.lookat[:] = [qpos[0], qpos[1], 0.65]
        renderer.update_scene(data, camera=cam, scene_option=opt)
        frame = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(frame, "RGBA")

        # Top HUD bar
        draw.rectangle((0, 0, 1280, 90), fill=(12, 18, 28, 235))
        draw.text(
            (20, 12),
            "RPO v2 Scheme 1 | Closed-Loop Legged-Inertial EKF + SE(2) Nav (Zero Extra Sensors)",
            font=font_lg,
            fill=(235, 244, 252),
        )
        err_now = float(np.linalg.norm(ekf_xy[i] - gt_xy[i]))
        pure_now = float(np.linalg.norm(pure_xy[i] - gt_xy[i]))
        draw.text(
            (20, 48),
            f"t={i*0.02:4.1f}s | State={states[i]:13s} | cmd=({cmd_hist[i,0]:+.2f}, {cmd_hist[i,1]:+.2f}, {cmd_hist[i,2]:+.2f}) | EKF err={err_now:.3f}m | PureIMU={pure_now:.2f}m",
            font=font_sm,
            fill=(165, 215, 235),
        )

        # Top-right 2D minimap inset
        draw.rectangle(
            (map_x0 - 10, map_y0 - 26, map_x0 + map_size + 10, map_y0 + map_size + 10),
            fill=(15, 22, 34, 215),
            outline=(90, 130, 170, 220),
            width=2,
        )
        draw.text((map_x0, map_y0 - 22), "Top-Down: GT (cyan) vs EKF (green)", font=font_sm, fill=(220, 232, 245))

        for obs in obstacles:
            ox, oy = world_to_px(np.array([obs.x, obs.y]))
            pr = max(3, int(obs.radius / span * map_size))
            pm = max(4, int((obs.radius + obs.margin) / span * map_size))
            draw.ellipse((ox - pm, oy - pm, ox + pm, oy + pm), outline=(239, 68, 68, 160), width=1)
            draw.ellipse((ox - pr, oy - pr, ox + pr, oy + pr), fill=(239, 68, 68, 140))

        for wp_idx, wp in enumerate(waypoints):
            wx, wy = world_to_px(np.array([wp.x, wp.y]))
            draw.ellipse((wx - 5, wy - 5, wx + 5, wy + 5), fill=(245, 158, 11, 240))
            draw.text((wx + 7, wy - 8), f"W{wp_idx+1}", font=font_sm, fill=(252, 211, 77))

        if i >= 2:
            stride = max(1, i // 200)
            gt_pts = [world_to_px(p) for p in gt_xy[: i + 1 : stride]]
            ekf_pts = [world_to_px(p) for p in ekf_xy[: i + 1 : stride]]
            if len(gt_pts) >= 2:
                draw.line(gt_pts, fill=(14, 165, 233, 255), width=3)
            if len(ekf_pts) >= 2:
                draw.line(ekf_pts, fill=(16, 185, 129, 255), width=2)

        gx, gy = world_to_px(gt_xy[i])
        ex, ey = world_to_px(ekf_xy[i])
        draw.ellipse((gx - 4, gy - 4, gx + 4, gy + 4), fill=(56, 189, 248, 255))
        draw.ellipse((ex - 4, ey - 4, ex + 4, ey + 4), fill=(52, 211, 153, 255))

        writer.append_data(np.asarray(frame))
    writer.close()
    renderer.close()


def run_closed_loop_nav(
    onnx_path: Path,
    waypoints: list[Waypoint],
    obstacles: list[CircularObstacle],
    max_duration_s: float = 34.0,
    warmup_s: float = 1.5,
    seed: int = 42,
) -> tuple[dict, dict[str, np.ndarray], mujoco.MjModel]:
    rng = np.random.default_rng(seed)
    model = build_mujoco_model(obstacles)
    data = mujoco.MjData(model)

    data.qpos[:3] = [0.0, 0.0, 0.747]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:] = Q_DEFAULT_URDF
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    gyr_adr = int(model.sensor("imu_ang_vel").adr[0])
    acc_adr = int(model.sensor("imu_acc").adr[0])

    # Load policy.onnx (RPO default.yaml)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    expected_dim = sess.get_inputs()[0].shape[1]
    obs_num = 78
    frame_stack = 10
    assert obs_num * frame_stack == expected_dim, (expected_dim,)

    input_buffer = np.zeros(expected_dim, dtype=np.float32)
    output_buffer = np.zeros(23, dtype=np.float32)
    usd2urdf = np.array(USD2URDF, dtype=np.int64)
    is_first_frame = True

    ekf = LeggedInertialEKF(EKFConfig(gravity=9.81, assume_flat_floor=True))
    ekf.reset(
        pos_w=np.array([0.0, 0.0, float(data.qpos[2])], dtype=np.float64),
        quat_wxyz=data.qpos[3:7].astype(np.float64),
        q_urdf=Q_DEFAULT_URDF.astype(np.float64),
    )

    planner = SE2LocalPlanner(PlannerConfig())
    planner.set_obstacles(obstacles)
    planner_started = False

    # Simulated HiPNUC HI14 IMU bias & noise (realistic mems imperfections)
    acc_bias_true = np.array([0.04, -0.03, -0.05], dtype=np.float64)
    pure_imu_pos = np.array([0.0, 0.0, float(data.qpos[2])], dtype=np.float64)
    pure_imu_vel = np.zeros(3, dtype=np.float64)

    control_dt = 0.02  # 50 Hz
    total_steps = int(round(max_duration_s / control_dt))
    warmup_steps = int(round(warmup_s / control_dt))

    qpos_traj = []
    gt_xy_hist = []
    ekf_xy_hist = []
    pure_xy_hist = []
    cmd_hist = []
    states_hist = []
    ekf_bias_hist = []
    infer_us = []
    fell = False
    goal_reached_time = None
    post_goal_hold_steps = 0

    acc_avg = np.array([0.0, 0.0, 9.81], dtype=np.float64)
    gyr_avg = np.zeros(3, dtype=np.float64)

    for step_idx in range(total_steps):
        q_urdf = data.qpos[7:].astype(np.float64)
        dq_urdf = data.qvel[6:].astype(np.float64)
        tau_urdf = data.actuator_force.astype(np.float64)

        # Simulated HiPNUC HI14 IMU readings with bias, white noise, and slight AHRS perturbation
        quat_true = data.qpos[3:7].astype(np.float64)
        quat_meas = perturb_quat_wxyz(quat_true, rng.normal(0.0, 0.0025, size=3))
        acc_meas = acc_avg + acc_bias_true + rng.normal(0.0, 0.03, size=3)
        gyr_meas = gyr_avg + rng.normal(0.0, 0.005, size=3)

        # Safety check (identical to InferenceNode::get_gravity_b_obs)
        grav_b = quat_wxyz_to_gravity_b(quat_meas.astype(np.float32))
        if grav_b[2] > -0.5 or data.qpos[2] < 0.42:
            fell = True
            break

        # 1. Pure-IMU baseline strapdown double integration (no kinematics)
        R_wb_meas = quat_to_rotmat(quat_meas)
        a_w_pure = R_wb_meas @ acc_meas - np.array([0.0, 0.0, 9.81])
        pure_imu_pos = pure_imu_pos + pure_imu_vel * control_dt + 0.5 * a_w_pure * (control_dt ** 2)
        pure_imu_vel = pure_imu_vel + a_w_pure * control_dt

        # 2. Legged-Inertial 15-state EKF
        ekf_state = ekf.step(
            lin_acc_b=acc_meas,
            ang_vel_b=gyr_meas,
            quat_wxyz=quat_meas,
            q_urdf=q_urdf,
            dq_urdf=dq_urdf,
            dt=control_dt,
            tau_urdf=tau_urdf,
        )
        pos_est = np.asarray(ekf_state["pos_w"], dtype=np.float64)
        yaw_est = float(ekf_state["yaw"])

        # 3. SE(2) Local Planner (strictly fed by EKF estimate!)
        if step_idx == warmup_steps:
            planner.set_waypoints(waypoints)
            planner_started = True

        if planner_started:
            cmd_vel, pstate = planner.compute_cmd_vel(pos_est[:2], yaw_est, control_dt)
        else:
            cmd_vel = np.zeros(3, dtype=np.float64)
            pstate = PlannerState.IDLE

        if pstate == PlannerState.GOAL_REACHED:
            if goal_reached_time is None:
                goal_reached_time = step_idx * control_dt
            post_goal_hold_steps += 1
        else:
            post_goal_hold_steps = 0

        # 4. Run real policy.onnx (ObsLayout: ang_vel:3, gravity_b:3, cmd_vel:3, dof_pos:23, dof_vel:23, last_action:23)
        dof_pos_usd = (q_urdf[usd2urdf] - Q_DEFAULT_URDF[usd2urdf]).astype(np.float32)
        dof_vel_usd = dq_urdf[usd2urdf].astype(np.float32)
        last_act_usd = output_buffer.copy()
        obs_single = np.concatenate(
            [
                gyr_meas.astype(np.float32),
                grav_b,
                cmd_vel.astype(np.float32),
                dof_pos_usd,
                dof_vel_usd,
                last_act_usd,
            ]
        )
        update_stacked_obs_frame_major(
            input_buffer, obs_single, obs_num, frame_stack, is_first_frame
        )
        is_first_frame = False

        t0 = time.perf_counter()
        out = sess.run(None, {in_name: input_buffer[None, :]})[0][0]
        infer_us.append((time.perf_counter() - t0) * 1e6)

        output_buffer[:] = out
        act_urdf = np.zeros(23, dtype=np.float32)
        act_urdf[usd2urdf] = output_buffer * 0.25 + Q_DEFAULT_URDF[usd2urdf]

        qpos_traj.append(data.qpos.copy())
        gt_xy_hist.append(data.qpos[:2].copy())
        ekf_xy_hist.append(pos_est[:2].copy())
        pure_xy_hist.append(pure_imu_pos[:2].copy())
        cmd_hist.append(cmd_vel.copy())
        states_hist.append(pstate.value)
        ekf_bias_hist.append(np.asarray(ekf_state["acc_bias"], dtype=np.float64).copy())

        if post_goal_hold_steps >= 50:  # Hold stationary 1.0 s after GOAL_REACHED
            break

        # 5. Step 250 Hz MuJoCo physics (5 ticks per 20 ms policy frame) and boxcar-average 500Hz->50Hz IMU
        data.ctrl[:] = act_urdf
        acc_sum = np.zeros(3, dtype=np.float64)
        gyr_sum = np.zeros(3, dtype=np.float64)
        for _ in range(5):
            mujoco.mj_step(model, data)
            acc_sum += data.sensordata[acc_adr : acc_adr + 3]
            gyr_sum += data.sensordata[gyr_adr : gyr_adr + 3]
        acc_avg = acc_sum / 5.0
        gyr_avg = gyr_sum / 5.0

    qpos_arr = np.asarray(qpos_traj)
    gt_xy = np.asarray(gt_xy_hist)
    ekf_xy = np.asarray(ekf_xy_hist)
    pure_xy = np.asarray(pure_xy_hist)

    left_chk = check_rpo_closed_chain_ankle(qpos_arr[:, 7 + 4], qpos_arr[:, 7 + 5], is_left=True)
    right_chk = check_rpo_closed_chain_ankle(qpos_arr[:, 7 + 10], qpos_arr[:, 7 + 11], is_left=False)

    gt_diffs = np.linalg.norm(np.diff(gt_xy, axis=0), axis=1)
    gt_path_len = float(np.sum(gt_diffs))
    ekf_errors = np.linalg.norm(ekf_xy - gt_xy, axis=1)
    pure_errors = np.linalg.norm(pure_xy - gt_xy, axis=1)

    obs_min_clearances = []
    for obs in obstacles:
        dists = np.linalg.norm(gt_xy - np.array([obs.x, obs.y]), axis=1)
        obs_min_clearances.append(float(np.min(dists) - obs.radius))

    final_wp = waypoints[-1]
    gt_final_yaw = float(quat_wxyz_to_rpy(qpos_arr[-1, 3:7])[2])
    gt_goal_pos_err = float(np.linalg.norm(gt_xy[-1] - np.array([final_wp.x, final_wp.y])))
    ekf_goal_pos_err = float(np.linalg.norm(ekf_xy[-1] - np.array([final_wp.x, final_wp.y])))

    summary = {
        "onnx_model": onnx_path.name,
        "duration_s": round(len(qpos_arr) * control_dt, 2),
        "fell": fell,
        "goal_reached": goal_reached_time is not None,
        "goal_reached_time_s": round(goal_reached_time, 2) if goal_reached_time is not None else None,
        "gt_path_length_m": round(gt_path_len, 4),
        "ekf_final_pos_err_vs_gt_m": round(float(ekf_errors[-1]), 4),
        "ekf_rmse_2d_m": round(float(np.sqrt(np.mean(ekf_errors ** 2))), 4),
        "ekf_max_err_2d_m": round(float(np.max(ekf_errors)), 4),
        "ekf_drift_ratio_pct": round(100.0 * float(ekf_errors[-1]) / max(gt_path_len, 1e-6), 2),
        "pure_imu_final_drift_m": round(float(pure_errors[-1]), 3),
        "ekf_final_goal_err_m": round(ekf_goal_pos_err, 4),
        "gt_final_goal_err_m": round(gt_goal_pos_err, 4),
        "gt_final_yaw_err_deg": round(float(np.degrees(abs(wrap_to_pi(final_wp.yaw - gt_final_yaw)))), 2),
        "min_obstacle_clearance_m": round(min(obs_min_clearances), 4) if obs_min_clearances else None,
        "true_acc_bias": acc_bias_true.tolist(),
        "estimated_acc_bias_final": [round(float(v), 4) for v in ekf_bias_hist[-1]],
        "mean_ort_cpu_latency_us": round(float(np.mean(infer_us)), 2),
        "left_ankle_closed_chain": left_chk,
        "right_ankle_closed_chain": right_chk,
    }
    logs = {
        "qpos": qpos_arr,
        "gt_xy": gt_xy,
        "ekf_xy": ekf_xy,
        "pure_xy": pure_xy,
        "cmd_vel": np.asarray(cmd_hist),
        "states": np.asarray(states_hist),
    }
    return summary, logs, model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--onnx",
        type=Path,
        default=REPO_ROOT / "deploy/roboparty_deploy/src/inference/robots/rpo/models/policy.onnx",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "sim2sim_results",
    )
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Multi-waypoint indoor navigation course with an obstacle along Leg 1
    waypoints = [
        Waypoint(1.8, 0.0, 0.0),
        Waypoint(1.8, 1.3, float(np.pi / 2.0)),
    ]
    obstacles = [CircularObstacle(0.95, 0.0, radius=0.18, margin=0.25)]

    summary, logs, model = run_closed_loop_nav(
        onnx_path=args.onnx,
        waypoints=waypoints,
        obstacles=obstacles,
        max_duration_s=36.0,
        warmup_s=1.5,
    )
    report_path = args.output_dir / "legged_nav_report.json"
    report_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if args.video and len(logs["qpos"]) > 0:
        render_comparison_video_and_plot(
            model=model,
            logs=logs,
            waypoints=waypoints,
            obstacles=obstacles,
            summary=summary,
            video_path=args.output_dir / "legged_nav_sim2sim.mp4",
            plot_path=args.output_dir / "legged_nav_sim2sim.png",
        )


if __name__ == "__main__":
    main()
