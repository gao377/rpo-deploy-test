"""Closed-Loop 250 Hz MuJoCo Sim2Sim Verification for RPO v2 Gamepad 3m Presets.

Tests the complete kinematic-model-matched stack (strictly blind to ground-truth qpos[:2]):
  HiPNUC HI14 simulated IMU (bias + noise) + 23 DM encoders
    -> LeggedInertialEKF (15-state /odom)
    -> JoyPresetTrigger (/joy D-Pad Up -> 'forward_3m', D-Pad Left -> 'left45_3m')
    -> SE2LocalPlanner (paired with identified rpo_se2_model.json)
    -> policy.onnx (250 Hz CPU MuJoCo FP64 + ORT CPU)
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
from roboparty_legged_nav.joy_preset_trigger import (  # noqa: E402
    JoyPresetTrigger,
    JoyTriggerConfig,
    compute_preset_target,
)
from roboparty_legged_nav.kinematic_model import SE2KinematicModel  # noqa: E402
from roboparty_legged_nav.kinematics import quat_wxyz_to_rpy, wrap_to_pi  # noqa: E402
from roboparty_legged_nav.odometry_ekf import EKFConfig, LeggedInertialEKF  # noqa: E402
from roboparty_legged_nav.se2_local_planner import (  # noqa: E402
    PlannerConfig,
    PlannerState,
    SE2LocalPlanner,
)
from sim2sim_legged_nav_verify import (  # noqa: E402
    Q_DEFAULT_URDF,
    USD2URDF,
    build_mujoco_model,
    perturb_quat_wxyz,
    quat_wxyz_to_gravity_b,
    update_stacked_obs_frame_major,
)


def run_joy_preset_mission(
    onnx_path: Path,
    model_json_path: Path,
    preset_name: str,
    max_duration_s: float = 28.0,
    warmup_s: float = 1.5,
    seed: int = 7,
) -> tuple[dict, dict[str, np.ndarray], mujoco.MjModel]:
    """Run one 250 Hz closed-loop MuJoCo Sim2Sim preset mission triggered via /joy."""
    rng = np.random.default_rng(seed)
    mj_model = build_mujoco_model([])
    data = mujoco.MjData(mj_model)

    data.qpos[:3] = [0.0, 0.0, 0.747]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:] = Q_DEFAULT_URDF
    data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, data)

    gyr_adr = int(mj_model.sensor("imu_ang_vel").adr[0])
    acc_adr = int(mj_model.sensor("imu_acc").adr[0])

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    in_name = sess.get_inputs()[0].name

    input_buffer = np.zeros(780, dtype=np.float32)
    output_buffer = np.zeros(23, dtype=np.float32)
    usd2urdf = np.array(USD2URDF, dtype=np.int64)
    is_first_frame = True

    kin_model = SE2KinematicModel.from_json(model_json_path)
    ekf = LeggedInertialEKF(EKFConfig(gravity=9.81, assume_flat_floor=True))
    ekf.reset(
        pos_w=np.array([0.0, 0.0, float(data.qpos[2])], dtype=np.float64),
        quat_wxyz=data.qpos[3:7].astype(np.float64),
        q_urdf=Q_DEFAULT_URDF.astype(np.float64),
    )

    cfg = PlannerConfig(
        vx_max=0.55,
        vx_min=-0.35,
        vy_max=0.30,
        vy_min=-0.30,
        wz_max=0.70,
        wz_min=-0.70,
        cruise_speed=0.38,
        max_acc_x=1.20,
        max_acc_y=0.60,
        max_acc_yaw=1.40,
        pos_tol=0.06,
        yaw_tol=0.05,
    )
    planner = SE2LocalPlanner(cfg, kinematic_model=kin_model)
    joy_trigger = JoyPresetTrigger(JoyTriggerConfig())

    acc_bias_true = np.array([0.04, -0.03, -0.05], dtype=np.float64)
    control_dt = 0.02
    total_steps = int(round(max_duration_s / control_dt))
    warmup_steps = int(round(warmup_s / control_dt))

    acc_avg = np.array([0.0, 0.0, 9.81], dtype=np.float64)
    gyr_avg = np.zeros(3, dtype=np.float64)

    qpos_traj = []
    gt_xy_hist = []
    ekf_xy_hist = []
    gt_yaw_hist = []
    ekf_yaw_hist = []
    cmd_hist = []
    state_hist = []
    infer_us = []
    fell = False

    target_world = (0.0, 0.0, 0.0)
    goal_reached_time = None
    latch_idx = None
    post_goal_hold = 0

    for step_idx in range(total_steps):
        q_urdf = data.qpos[7:].astype(np.float64)
        dq_urdf = data.qvel[6:].astype(np.float64)
        tau_urdf = data.actuator_force.astype(np.float64)

        quat_true = data.qpos[3:7].astype(np.float64)
        quat_meas = perturb_quat_wxyz(quat_true, rng.normal(0.0, 0.0025, size=3))
        acc_meas = acc_avg + acc_bias_true + rng.normal(0.0, 0.03, size=3)
        gyr_meas = gyr_avg + rng.normal(0.0, 0.005, size=3)

        grav_b = quat_wxyz_to_gravity_b(quat_meas.astype(np.float32))
        if grav_b[2] > -0.5 or data.qpos[2] < 0.42:
            fell = True
            break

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
        vel_b_est = np.asarray(ekf_state["vel_b"], dtype=np.float64)
        yaw_est = float(ekf_state["yaw"])

        # Simulate operator /joy button press right after stand warmup
        axes = [0.0] * 8
        buttons = [0] * 8
        if step_idx == warmup_steps:
            if preset_name == "forward_3m":
                axes[7] = 1.0  # D-Pad Up
            elif preset_name == "left45_3m":
                axes[6] = 1.0  # D-Pad Left

        nav_active = planner.status()["state"] != PlannerState.IDLE.value
        event = joy_trigger.process(axes, buttons, nav_active=nav_active)
        if event == preset_name:
            wp = planner.set_preset_goal(preset_name, pos_est[:2], yaw_est)
            target_world = (wp.x, wp.y, wp.yaw)

        cmd_vel, pstate = planner.compute_cmd_vel(
            pos_est[:2],
            yaw_est,
            control_dt,
            odom_age_s=0.0,
            measured_vel_b=(float(vel_b_est[0]), float(vel_b_est[1]), float(gyr_meas[2])),
        )

        if pstate == PlannerState.GOAL_REACHED:
            if goal_reached_time is None:
                goal_reached_time = step_idx * control_dt
                latch_idx = len(qpos_traj)
            post_goal_hold += 1
        else:
            post_goal_hold = 0

        dof_pos_usd = (q_urdf[usd2urdf] - Q_DEFAULT_URDF[usd2urdf]).astype(np.float32)
        dof_vel_usd = dq_urdf[usd2urdf].astype(np.float32)
        obs_single = np.concatenate(
            [
                gyr_meas.astype(np.float32),
                grav_b,
                cmd_vel.astype(np.float32),
                dof_pos_usd,
                dof_vel_usd,
                output_buffer.copy(),
            ]
        )
        update_stacked_obs_frame_major(input_buffer, obs_single, 78, 10, is_first_frame)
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
        gt_yaw_hist.append(float(quat_wxyz_to_rpy(data.qpos[3:7])[2]))
        ekf_yaw_hist.append(yaw_est)
        cmd_hist.append(cmd_vel.copy())
        state_hist.append(pstate.value)

        if post_goal_hold >= 50:
            break

        data.ctrl[:] = act_urdf
        acc_sum = np.zeros(3, dtype=np.float64)
        gyr_sum = np.zeros(3, dtype=np.float64)
        for _ in range(5):
            mujoco.mj_step(mj_model, data)
            acc_sum += data.sensordata[acc_adr : acc_adr + 3]
            gyr_sum += data.sensordata[gyr_adr : gyr_adr + 3]
        acc_avg = acc_sum / 5.0
        gyr_avg = gyr_sum / 5.0

    qpos_arr = np.asarray(qpos_traj)
    gt_xy = np.asarray(gt_xy_hist)
    ekf_xy = np.asarray(ekf_xy_hist)
    gt_yaw = np.asarray(gt_yaw_hist)

    # Ideal ground-truth preset target from robot pose at trigger step
    start_gt_xy = gt_xy[min(warmup_steps, len(gt_xy) - 1)]
    start_gt_yaw = gt_yaw[min(warmup_steps, len(gt_yaw) - 1)]
    gt_goal_expected = compute_preset_target(
        preset_name, float(start_gt_xy[0]), float(start_gt_xy[1]), float(start_gt_yaw)
    )

    path_len = float(np.sum(np.linalg.norm(np.diff(gt_xy, axis=0), axis=1)))
    ekf_errs = np.linalg.norm(ekf_xy - gt_xy, axis=1)
    ekf_final_goal_err = float(
        np.hypot(ekf_xy[-1, 0] - target_world[0], ekf_xy[-1, 1] - target_world[1])
    )
    gt_final_goal_err = float(
        np.hypot(gt_xy[-1, 0] - gt_goal_expected[0], gt_xy[-1, 1] - gt_goal_expected[1])
    )
    gt_dist_moved = float(np.linalg.norm(gt_xy[-1] - start_gt_xy))
    gt_bearing_deg = float(
        np.degrees(
            wrap_to_pi(
                np.arctan2(gt_xy[-1, 1] - start_gt_xy[1], gt_xy[-1, 0] - start_gt_xy[0])
                - start_gt_yaw
            )
        )
    )
    gt_yaw_err_deg = float(np.degrees(abs(wrap_to_pi(gt_goal_expected[2] - gt_yaw[-1]))))
    yaw_at_latch = gt_yaw[latch_idx] if latch_idx is not None and latch_idx < len(gt_yaw) else gt_yaw[-1]
    arrival_yaw_err_deg = float(np.degrees(abs(wrap_to_pi(gt_goal_expected[2] - yaw_at_latch))))
    tail_n = min(50, len(gt_xy))
    tail_dists = np.linalg.norm(gt_xy[-tail_n:] - np.array([gt_goal_expected[0], gt_goal_expected[1]]), axis=1)
    settle_p95_m = float(np.percentile(tail_dists, 95))

    # Lateral deviation from ideal 3m ray (5%..95% of path)
    ray_dir = np.array(
        [
            gt_goal_expected[0] - start_gt_xy[0],
            gt_goal_expected[1] - start_gt_xy[1],
        ]
    )
    ray_norm = max(float(np.linalg.norm(ray_dir)), 1e-6)
    ray_u = ray_dir / ray_norm
    rel = gt_xy[warmup_steps:] - start_gt_xy
    along = rel @ ray_u
    cross = -ray_u[1] * rel[:, 0] + ray_u[0] * rel[:, 1]
    mask = (along >= 0.15) & (along <= 0.95 * ray_norm)
    cross_rmse = float(np.sqrt(np.mean(cross[mask] ** 2))) if np.any(mask) else 0.0

    left_chk = check_rpo_closed_chain_ankle(qpos_arr[:, 7 + 4], qpos_arr[:, 7 + 5], is_left=True)
    right_chk = check_rpo_closed_chain_ankle(qpos_arr[:, 7 + 10], qpos_arr[:, 7 + 11], is_left=False)

    summary = {
        "preset": preset_name,
        "trigger_method": "D-Pad Up (axes[7]=1.0)" if preset_name == "forward_3m" else "D-Pad Left (axes[6]=1.0)",
        "duration_s": round(len(qpos_arr) * control_dt, 2),
        "fell": fell,
        "goal_reached": goal_reached_time is not None,
        "goal_reached_time_s": round(goal_reached_time, 2) if goal_reached_time is not None else None,
        "expected_goal_gt": [round(float(v), 4) for v in gt_goal_expected],
        "actual_final_gt_xy": [round(float(gt_xy[-1, 0]), 4), round(float(gt_xy[-1, 1]), 4)],
        "actual_distance_gt_m": round(gt_dist_moved, 4),
        "actual_bearing_deg": round(gt_bearing_deg, 2),
        "gt_final_goal_err_m": round(gt_final_goal_err, 4),
        "ekf_final_goal_err_m": round(ekf_final_goal_err, 4),
        "arrival_yaw_err_deg": round(arrival_yaw_err_deg, 2),
        "gt_final_yaw_err_deg": round(gt_yaw_err_deg, 2),
        "settle_p95_m": round(settle_p95_m, 4),
        "cross_track_rmse_m": round(cross_rmse, 4),
        "ekf_rmse_2d_m": round(float(np.sqrt(np.mean(ekf_errs ** 2))), 4),
        "ekf_drift_ratio_pct": round(100.0 * float(ekf_errs[-1]) / max(path_len, 1e-6), 2),
        "mean_ort_cpu_latency_us": round(float(np.mean(infer_us)), 2),
        "left_ankle_closed_chain": left_chk,
        "right_ankle_closed_chain": right_chk,
    }
    logs = {
        "qpos": qpos_arr,
        "gt_xy": gt_xy,
        "ekf_xy": ekf_xy,
        "cmd_vel": np.asarray(cmd_hist),
        "states": np.asarray(state_hist),
        "expected_goal_gt": np.asarray(gt_goal_expected),
        "start_gt_xy": start_gt_xy,
    }
    return summary, logs, mj_model


def render_combined_video_and_plot(
    mj_model: mujoco.MjModel,
    results: dict[str, tuple[dict, dict[str, np.ndarray]]],
    video_path: Path,
    plot_path: Path,
) -> None:
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageFont

    # 1. Plot both 3m preset trajectories & position/bearing accuracy
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), dpi=160)
    colors = {"forward_3m": ("#0ea5e9", "#10b981"), "left45_3m": ("#6366f1", "#f59e0b")}
    labels = {"forward_3m": "Preset 1: Forward 3.0 m (D-Pad Up)", "left45_3m": "Preset 2: Front-Left 45° 3.0 m (D-Pad Left)"}

    ax0 = axes[0]
    for pname, (summ, lg) in results.items():
        c_gt, c_ekf = colors[pname]
        gt = lg["gt_xy"]
        ekf = lg["ekf_xy"]
        exp_g = lg["expected_goal_gt"]
        st = lg["start_gt_xy"]
        ax0.plot(gt[:, 0], gt[:, 1], color=c_gt, lw=2.6, label=f"{labels[pname]} GT")
        ax0.plot(ekf[:, 0], ekf[:, 1], "--", color=c_ekf, lw=2.0, label=f"{pname} EKF")
        ax0.plot([st[0], exp_g[0]], [st[1], exp_g[1]], ":", color="gray", lw=1.2)
        ax0.scatter([exp_g[0]], [exp_g[1]], marker="*", s=160, color=c_gt, edgecolor="k", zorder=6)
        ax0.annotate(
            f"{pname}\nerr={summ['gt_final_goal_err_m']*100:.1f}cm",
            (exp_g[0] - 0.15, exp_g[1] + 0.14),
            fontsize=8.5,
            fontweight="bold",
        )
    ax0.set_aspect("equal", "box")
    ax0.grid(True, alpha=0.3)
    ax0.set_title("RPO v2 Closed-Loop 3m Gamepad Presets (Blind EKF -> policy.onnx)")
    ax0.set_xlabel("World X (m)")
    ax0.set_ylabel("World Y (m)")
    ax0.legend(loc="best", fontsize=8)

    ax1 = axes[1]
    for pname, (summ, lg) in results.items():
        c_gt, _ = colors[pname]
        t_ax = np.arange(len(lg["gt_xy"])) * 0.02
        err_ekf = np.linalg.norm(lg["ekf_xy"] - lg["gt_xy"], axis=1)
        ax1.plot(
            t_ax,
            err_ekf * 100.0,
            color=c_gt,
            lw=2.2,
            label=f"{pname}: EKF RMSE={summ['ekf_rmse_2d_m']*100:.1f}cm ({summ['ekf_drift_ratio_pct']:.2f}%)",
        )
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Blind 15-State Legged-EKF Position Error (cm)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("2D EKF Error vs MuJoCo GT (cm)")
    ax1.legend(loc="best", fontsize=9)
    plt.tight_layout()
    fig.savefig(str(plot_path))
    plt.close(fig)

    # 2. Render sequential 720p video covering both preset missions with live inset map
    mj_model.vis.global_.offwidth = 1280
    mj_model.vis.global_.offheight = 720
    mj_model.vis.headlight.ambient[:] = [0.28, 0.28, 0.28]
    mj_model.vis.headlight.diffuse[:] = [0.5, 0.5, 0.5]
    renderer = mujoco.Renderer(mj_model, height=720, width=1280)
    data = mujoco.MjData(mj_model)
    cam = mujoco.MjvCamera()
    cam.distance = 3.2
    cam.azimuth = 140
    cam.elevation = -22
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)
    font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)

    map_x0, map_y0, map_size = 960, 105, 295
    x_min, x_max, y_min, y_max = -0.3, 3.5, -0.5, 3.0
    span = max(x_max - x_min, y_max - y_min)
    cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)

    def w2px(xy: np.ndarray) -> tuple[int, int]:
        return (
            map_x0 + int(((xy[0] - cx) / span + 0.5) * map_size),
            map_y0 + int((0.5 - (xy[1] - cy) / span) * map_size),
        )

    writer = imageio.get_writer(
        str(video_path), fps=50, codec="libx264", quality=8, macro_block_size=1
    )
    for pname, (summ, lg) in results.items():
        qpos_traj = lg["qpos"]
        gt_xy = lg["gt_xy"]
        ekf_xy = lg["ekf_xy"]
        cmds = lg["cmd_vel"]
        states = lg["states"]
        exp_g = lg["expected_goal_gt"]
        st = lg["start_gt_xy"]
        for i, qpos in enumerate(qpos_traj):
            data.qpos[:] = qpos
            mujoco.mj_forward(mj_model, data)
            cam.lookat[:] = [qpos[0], qpos[1], 0.65]
            renderer.update_scene(data, camera=cam, scene_option=opt)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame, "RGBA")
            draw.rectangle((0, 0, 1280, 90), fill=(12, 18, 28, 235))
            draw.text(
                (20, 12),
                f"RPO v2 Model-Matched Nav | {summ['trigger_method']} -> {pname}",
                font=font_lg,
                fill=(235, 244, 252),
            )
            dist_gt = float(np.linalg.norm(gt_xy[i] - st))
            err_ekf = float(np.linalg.norm(ekf_xy[i] - gt_xy[i]))
            draw.text(
                (20, 48),
                f"t={i*0.02:4.1f}s | {states[i]:12s} | cmd=({cmds[i,0]:+.2f},{cmds[i,1]:+.2f},{cmds[i,2]:+.2f}) | d_GT={dist_gt:.2f}m | EKF err={err_ekf*100:.1f}cm",
                font=font_sm,
                fill=(165, 215, 235),
            )
            draw.rectangle(
                (map_x0 - 8, map_y0 - 24, map_x0 + map_size + 8, map_y0 + map_size + 8),
                fill=(15, 22, 34, 215),
                outline=(90, 130, 170, 220),
                width=2,
            )
            draw.text((map_x0, map_y0 - 20), "Top-Down GT (cyan) / EKF (green)", font=font_sm, fill=(220, 232, 245))
            sx, sy = w2px(st)
            gx_t, gy_t = w2px(exp_g[:2])
            draw.line([(sx, sy), (gx_t, gy_t)], fill=(180, 180, 180, 140), width=1)
            draw.ellipse((gx_t - 6, gy_t - 6, gx_t + 6, gy_t + 6), fill=(245, 158, 11, 240))
            if i >= 2:
                stride = max(1, i // 180)
                draw.line([w2px(p) for p in gt_xy[: i + 1 : stride]], fill=(14, 165, 233, 255), width=3)
                draw.line([w2px(p) for p in ekf_xy[: i + 1 : stride]], fill=(16, 185, 129, 255), width=2)
            px, py = w2px(gt_xy[i])
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(56, 189, 248, 255))
            writer.append_data(np.asarray(frame))
    writer.close()
    renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--onnx",
        type=Path,
        default=REPO_ROOT / "deploy/roboparty_deploy/src/inference/robots/rpo/models/policy.onnx",
    )
    parser.add_argument(
        "--model-json",
        type=Path,
        default=REPO_ROOT / "deploy/roboparty_deploy/src/legged_nav/config/rpo_se2_model.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "sim2sim_results",
    )
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    mj_model = None
    for idx, pname in enumerate(["forward_3m", "left45_3m"]):
        summ, lg, mj_model = run_joy_preset_mission(
            onnx_path=args.onnx,
            model_json_path=args.model_json,
            preset_name=pname,
            max_duration_s=28.0,
            warmup_s=1.5,
            seed=100 + idx,
        )
        results[pname] = (summ, lg)

    report = {k: v[0] for k, v in results.items()}
    (args.output_dir / "rpo_joy_3m_presets_report.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))

    if args.video and mj_model is not None:
        render_combined_video_and_plot(
            mj_model=mj_model,
            results=results,
            video_path=args.output_dir / "rpo_joy_3m_presets_sim2sim.mp4",
            plot_path=args.output_dir / "rpo_joy_3m_presets_sim2sim.png",
        )


if __name__ == "__main__":
    main()
