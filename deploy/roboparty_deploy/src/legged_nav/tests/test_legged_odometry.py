"""Unit and trajectory tests for RPO v2 kinematics and 15-state legged inertial EKF."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from roboparty_legged_nav.kinematics import (
    SOLE_OFFSET_LOCAL,
    axis_angle_to_rotmat,
    leg_fk,
    leg_sole_jacobian,
    quat_wxyz_to_rotmat,
    quat_wxyz_to_rpy,
    rotmat_to_quat_wxyz,
    wrap_to_pi,
)
from roboparty_legged_nav.odometry_ekf import EKFConfig, LeggedInertialEKF

_URDF_PATH = (
    Path(__file__).resolve().parents[5]
    / "description"
    / "rpo_description"
    / "urdf"
    / "rpo.urdf"
)


def _rotation_error_rad(R_a: np.ndarray, R_b: np.ndarray) -> float:
    diff_fro = float(np.linalg.norm(R_a - R_b, ord="fro"))
    return float(2.0 * np.arcsin(np.clip(diff_fro / (2.0 * np.sqrt(2.0)), 0.0, 1.0)))


def _solve_leg_ik(
    p_sole_b_target: np.ndarray,
    side: str,
    q_init: np.ndarray,
    iters: int = 25,
    damping: float = 1e-4,
) -> np.ndarray:
    """Damped least-squares 3-DoF position IK for generating consistent gait trajectories."""
    q = q_init.copy()
    I3 = np.eye(3, dtype=np.float64)
    for _ in range(iters):
        p_cur, _, _ = leg_fk(q, side, SOLE_OFFSET_LOCAL)
        err = p_sole_b_target - p_cur
        if float(np.linalg.norm(err)) < 1e-9:
            break
        J = leg_sole_jacobian(q, side, SOLE_OFFSET_LOCAL)
        dq = J.T @ np.linalg.solve(J @ J.T + damping * I3, err)
        q = q + dq
    return q


def test_leg_fk_matches_mujoco_urdf():
    """Compare leg_fk ankle pose against MuJoCo MjModel loaded from rpo.urdf across 50 samples."""
    mujoco = pytest.importorskip("mujoco")
    assert _URDF_PATH.is_file(), f"Missing URDF at {_URDF_PATH}"

    model = mujoco.MjModel.from_xml_path(str(_URDF_PATH))
    data = mujoco.MjData(model)

    left_jnt_names = [
        "left_thigh_yaw_joint",
        "left_thigh_roll_joint",
        "left_thigh_pitch_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
    ]
    right_jnt_names = [
        "right_thigh_yaw_joint",
        "right_thigh_roll_joint",
        "right_thigh_pitch_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ]
    left_qpos_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in left_jnt_names]
    right_qpos_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in right_jnt_names]
    left_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    right_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    rng = np.random.default_rng(42)
    max_pos_err = 0.0
    max_rot_err = 0.0

    for _ in range(50):
        q_left = rng.uniform(
            [-0.8, -0.15, -1.5, -0.1, -0.5, -0.4],
            [0.15, 0.8, 0.6, 2.0, 0.5, 0.4],
        )
        q_right = rng.uniform(
            [-0.15, -0.8, -1.5, -0.1, -0.5, -0.4],
            [0.8, 0.15, 0.6, 2.0, 0.5, 0.4],
        )
        data.qpos[:] = 0.0
        for idx, adr in enumerate(left_qpos_adr):
            data.qpos[adr] = q_left[idx]
        for idx, adr in enumerate(right_qpos_adr):
            data.qpos[adr] = q_right[idx]
        mujoco.mj_kinematics(model, data)

        for side, q_leg, body_id in (
            ("left", q_left, left_body_id),
            ("right", q_right, right_body_id),
        ):
            p_sole, p_ankle, R_ankle = leg_fk(q_leg, side)
            p_mj = data.xpos[body_id]
            R_mj = data.xmat[body_id].reshape(3, 3)

            pos_err = float(np.linalg.norm(p_ankle - p_mj))
            rot_err = _rotation_error_rad(R_ankle, R_mj)
            max_pos_err = max(max_pos_err, pos_err)
            max_rot_err = max(max_rot_err, rot_err)

            # Verify sole offset projection consistency
            expected_sole = p_ankle + R_ankle @ SOLE_OFFSET_LOCAL
            assert np.allclose(p_sole, expected_sole, atol=1e-12)

    print(f"[FK vs MuJoCo] max_pos_err={max_pos_err:.3e} m, max_rot_err={max_rot_err:.3e} rad")
    assert max_pos_err < 1e-5, f"max_pos_err={max_pos_err}"
    assert max_rot_err < 1e-5, f"max_rot_err={max_rot_err}"


def test_leg_sole_jacobian_matches_finite_difference():
    """Compare analytical leg_sole_jacobian against central finite differences across 20 configs."""
    rng = np.random.default_rng(123)
    eps = 1e-6
    max_err = 0.0

    for _ in range(20):
        for side in ("left", "right"):
            q = rng.uniform(-0.8, 0.8, size=6)
            q[3] = abs(q[3]) + 0.2  # bent knee
            J_ana = leg_sole_jacobian(q, side)
            J_num = np.zeros((3, 6), dtype=np.float64)
            for j in range(6):
                dq = np.zeros(6, dtype=np.float64)
                dq[j] = eps
                p_plus, _, _ = leg_fk(q + dq, side)
                p_minus, _, _ = leg_fk(q - dq, side)
                J_num[:, j] = (p_plus - p_minus) / (2.0 * eps)

            err = float(np.max(np.abs(J_ana - J_num)))
            max_err = max(max_err, err)

    print(f"[Jacobian vs FD] max_err={max_err:.3e}")
    assert max_err < 1e-6, f"max Jacobian error={max_err}"


def test_rotation_helpers_consistency():
    """Sanity check quaternion, rotation matrix, RPY, and wrap_to_pi helpers."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        axis = rng.normal(size=3)
        angle = float(rng.uniform(-np.pi, np.pi))
        R = axis_angle_to_rotmat(axis, angle)
        q = rotmat_to_quat_wxyz(R)
        R_rt = quat_wxyz_to_rotmat(q)
        assert _rotation_error_rad(R, R_rt) < 1e-12
    rpy = quat_wxyz_to_rpy(rotmat_to_quat_wxyz(axis_angle_to_rotmat([0, 0, 1], 1.2)))
    assert np.allclose(rpy, [0.0, 0.0, 1.2], atol=1e-12)
    assert abs(wrap_to_pi(3.5 * np.pi) - (-0.5 * np.pi)) < 1e-12


def test_stationary_standing_bias_and_drift():
    """10 s stationary standing at 50 Hz with accelerometer bias and Gaussian noise."""
    rng = np.random.default_rng(99)
    dt = 0.02
    steps = int(10.0 / dt)

    q_stand_leg = np.array([0.0, 0.0, -0.35, 0.70, -0.35, 0.0], dtype=np.float64)
    q_urdf = np.concatenate([q_stand_leg, q_stand_leg])
    dq_urdf = np.zeros(12, dtype=np.float64)

    p_sole_l, _, _ = leg_fk(q_stand_leg, "left")
    z_base_true = -float(p_sole_l[2])
    pos_true = np.array([0.0, 0.0, z_base_true], dtype=np.float64)
    quat_true = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    bias_true = np.array([0.06, -0.04, -0.08], dtype=np.float64)
    ekf = LeggedInertialEKF(EKFConfig())
    ekf.reset(pos_w=pos_true, quat_wxyz=quat_true, q_urdf=q_urdf)

    max_drift = 0.0
    for _ in range(steps):
        lin_acc_b = np.array([0.0, 0.0, ekf.cfg.gravity]) + bias_true + rng.normal(0.0, 0.02, size=3)
        ang_vel_b = rng.normal(0.0, 0.005, size=3)
        q_meas = q_urdf + rng.normal(0.0, 0.0005, size=12)
        dq_meas = dq_urdf + rng.normal(0.0, 0.003, size=12)

        state = ekf.step(lin_acc_b, ang_vel_b, quat_true, q_meas, dq_meas, dt)
        drift = float(np.linalg.norm(state["pos_w"] - pos_true))
        max_drift = max(max_drift, drift)

    final_state = ekf.get_state()
    final_drift = float(np.linalg.norm(final_state["pos_w"] - pos_true))
    bias_err = float(np.linalg.norm(final_state["acc_bias"] - bias_true))

    print(
        f"[Standing 10s] max_drift={max_drift:.5f} m, final_drift={final_drift:.5f} m, "
        f"bias_err={bias_err:.5f} m/s^2"
    )
    assert max_drift < 0.005, f"max_drift={max_drift:.5f} m"
    assert final_drift < 0.005, f"final_drift={final_drift:.5f} m"
    assert bias_err < 0.02, f"bias_err={bias_err:.5f} m/s^2, est={final_state['acc_bias']}"


def test_walking_forward_and_turn_trajectory():
    """Synthetic alternating-foot walking: 2.0 m path + 90 deg yaw turn over 8 s at 50 Hz."""
    rng = np.random.default_rng(2026)
    dt = 0.02
    duration = 8.0
    steps = int(duration / dt)
    times = np.arange(steps + 2) * dt

    # Smooth trajectory: 2.0 m arc length forward while turning +pi/2 rad over 8 s
    v_fwd = 2.0 / duration  # 0.25 m/s
    omega_z = (0.5 * np.pi) / duration  # pi/16 rad/s

    q_stand_leg = np.array([0.0, 0.0, -0.35, 0.70, -0.35, 0.0], dtype=np.float64)
    p_sole_l0, _, _ = leg_fk(q_stand_leg, "left")
    p_sole_r0, _, _ = leg_fk(q_stand_leg, "right")
    z_base = -0.5 * (float(p_sole_l0[2]) + float(p_sole_r0[2]))

    # Lateral foot offsets relative to base in body frame
    y_l0 = float(p_sole_l0[1])
    y_r0 = float(p_sole_r0[1])
    x_l0 = float(p_sole_l0[0])
    x_r0 = float(p_sole_r0[0])

    def base_pose_at(t: float) -> tuple[np.ndarray, np.ndarray, float]:
        yaw = omega_z * min(t, duration)
        # Integrate x(t) = v_fwd * cos(omega*t), y(t) = v_fwd * sin(omega*t)
        if t <= duration:
            x = (v_fwd / omega_z) * np.sin(yaw)
            y = (v_fwd / omega_z) * (1.0 - np.cos(yaw))
        else:
            yaw_end = 0.5 * np.pi
            x = (v_fwd / omega_z) * np.sin(yaw_end)
            y = (v_fwd / omega_z) * (1.0 - np.cos(yaw_end))
        p = np.array([x, y, z_base + 0.008 * np.sin(2.0 * np.pi * t / 0.5)], dtype=np.float64)
        q_wxyz = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)
        return p, q_wxyz, yaw

    def nominal_foot_w(t: float, side: str) -> np.ndarray:
        p_b, q_wxyz, _ = base_pose_at(t)
        R_wb = quat_wxyz_to_rotmat(q_wxyz)
        local_xy = np.array([x_l0 if side == "left" else x_r0, y_l0 if side == "left" else y_r0, 0.0])
        p_w = p_b + R_wb @ local_xy
        p_w[2] = 0.0
        return p_w

    # Alternating 0.5 s step cycles: [0.0..0.05] double support, [0.05..0.5] swing
    step_period = 0.5
    ds_frac = 0.1  # 0.05 s double support at start of each half-stride

    def foot_world_pos(t: float, side: str) -> np.ndarray:
        cycle_idx = int(np.floor(t / step_period))
        phase = (t - cycle_idx * step_period) / step_period
        swing_side = "left" if (cycle_idx % 2 == 0) else "right"
        if side != swing_side or phase < ds_frac:
            # Stance foot anchored at nominal pose of the midpoint of its stance window
            t_anchor = max(0.0, (cycle_idx + 0.5) * step_period) if side != swing_side else max(0.0, (cycle_idx - 0.5) * step_period)
            if cycle_idx == 0 and side == swing_side:
                t_anchor = 0.0
            return nominal_foot_w(t_anchor, side)
        # Swing interpolation from previous stance anchor to next stance anchor
        u = (phase - ds_frac) / (1.0 - ds_frac)
        u_smooth = 0.5 * (1.0 - np.cos(np.pi * u))
        t_prev = 0.0 if cycle_idx == 0 else (cycle_idx - 0.5) * step_period
        t_next = min(duration, (cycle_idx + 1.5) * step_period)
        p_start = nominal_foot_w(t_prev, side)
        p_end = nominal_foot_w(t_next, side)
        p = (1.0 - u_smooth) * p_start + u_smooth * p_end
        p[2] = 0.045 * np.sin(np.pi * u)
        return p

    # Precompute base poses, accelerations, and consistent IK joint angles
    p_base_arr = np.zeros((len(times), 3), dtype=np.float64)
    q_wxyz_arr = np.zeros((len(times), 4), dtype=np.float64)
    q_urdf_arr = np.zeros((len(times), 12), dtype=np.float64)

    q_l_cur = q_stand_leg.copy()
    q_r_cur = q_stand_leg.copy()
    for k, t in enumerate(times):
        p_b, q_wxyz, _ = base_pose_at(float(t))
        R_wb = quat_wxyz_to_rotmat(q_wxyz)
        p_base_arr[k] = p_b
        q_wxyz_arr[k] = q_wxyz

        p_l_b = R_wb.T @ (foot_world_pos(float(t), "left") - p_b)
        p_r_b = R_wb.T @ (foot_world_pos(float(t), "right") - p_b)
        q_l_cur = _solve_leg_ik(p_l_b, "left", q_l_cur)
        q_r_cur = _solve_leg_ik(p_r_b, "right", q_r_cur)
        q_urdf_arr[k, 0:6] = q_l_cur
        q_urdf_arr[k, 6:12] = q_r_cur

        # Confirm IK converged accurately
        err_l = float(np.linalg.norm(leg_fk(q_l_cur, "left")[0] - p_l_b))
        err_r = float(np.linalg.norm(leg_fk(q_r_cur, "right")[0] - p_r_b))
        assert err_l < 1e-5 and err_r < 1e-5

    ekf = LeggedInertialEKF(EKFConfig())
    ekf.reset(pos_w=p_base_arr[0], quat_wxyz=q_wxyz_arr[0], q_urdf=q_urdf_arr[0])

    bias_true = np.array([0.05, -0.04, 0.06], dtype=np.float64)
    pos_errors = []

    for k in range(1, steps + 1):
        a_w_true = (p_base_arr[k + 1] - 2.0 * p_base_arr[k] + p_base_arr[k - 1]) / (dt * dt)
        R_wb = quat_wxyz_to_rotmat(q_wxyz_arr[k])
        lin_acc_b = (
            R_wb.T @ (a_w_true + np.array([0.0, 0.0, ekf.cfg.gravity]))
            + bias_true
            + rng.normal(0.0, 0.03, size=3)
        )
        ang_vel_b = np.array([0.0, 0.0, omega_z]) + rng.normal(0.0, 0.005, size=3)
        dq_true = (q_urdf_arr[k + 1] - q_urdf_arr[k - 1]) / (2.0 * dt)

        q_meas = q_urdf_arr[k] + rng.normal(0.0, 0.0008, size=12)
        dq_meas = dq_true + rng.normal(0.0, 0.005, size=12)

        state = ekf.step(lin_acc_b, ang_vel_b, q_wxyz_arr[k], q_meas, dq_meas, dt)
        pos_errors.append(state["pos_w"] - p_base_arr[k])

    err_arr = np.asarray(pos_errors, dtype=np.float64)
    rmse_3d = float(np.sqrt(np.mean(np.sum(err_arr ** 2, axis=1))))
    rmse_2d = float(np.sqrt(np.mean(np.sum(err_arr[:, :2] ** 2, axis=1))))
    final_err = float(np.linalg.norm(err_arr[-1]))

    print(
        f"[Walking 8s] rmse_2d={rmse_2d:.5f} m, rmse_3d={rmse_3d:.5f} m, "
        f"final_err={final_err:.5f} m"
    )
    assert rmse_2d < 0.05, f"rmse_2d={rmse_2d:.4f} m"
    assert rmse_3d < 0.05, f"rmse_3d={rmse_3d:.4f} m"
    assert final_err < 0.06, f"final_err={final_err:.4f} m"
