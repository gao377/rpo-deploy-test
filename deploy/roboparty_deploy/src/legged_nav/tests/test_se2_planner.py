"""Closed-loop 50 Hz unit tests for SE2LocalPlanner."""

from __future__ import annotations

import math

import numpy as np

from roboparty_legged_nav.se2_local_planner import (
    CircularObstacle,
    PlannerConfig,
    PlannerState,
    SE2LocalPlanner,
    Waypoint,
    wrap_to_pi,
)


def _simulate_closed_loop(
    planner: SE2LocalPlanner,
    start_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dt: float = 0.02,
    max_time_s: float = 40.0,
) -> dict[str, object]:
    """Run closed-loop 50 Hz holonomic/unicycle SE(2) simulation."""
    x, y, yaw = start_pose
    steps = int(round(max_time_s / dt))
    poses = np.zeros((steps + 1, 3), dtype=np.float64)
    poses[0] = [x, y, yaw]
    cmds = np.zeros((steps, 3), dtype=np.float64)
    states: list[PlannerState] = []

    settled_steps = 0
    used_steps = 0
    for k in range(steps):
        cmd, state = planner.compute_cmd_vel([x, y], yaw, dt, odom_age_s=0.0)
        cmds[k] = cmd
        states.append(state)
        c = math.cos(yaw)
        s = math.sin(yaw)
        x += (cmd[0] * c - cmd[1] * s) * dt
        y += (cmd[0] * s + cmd[1] * c) * dt
        yaw = wrap_to_pi(yaw + cmd[2] * dt)
        poses[k + 1] = [x, y, yaw]
        used_steps = k + 1

        if state == PlannerState.GOAL_REACHED and np.allclose(cmd, 0.0, atol=1e-6):
            settled_steps += 1
            if settled_steps >= 5:
                break
        else:
            settled_steps = 0

    return {
        "poses": poses[: used_steps + 1],
        "cmds": cmds[:used_steps],
        "states": states,
        "final_pose": poses[used_steps],
        "final_cmd": cmds[used_steps - 1],
        "final_state": states[-1],
    }


def _assert_bounds_and_slew(
    cmds: np.ndarray, cfg: PlannerConfig, dt: float
) -> None:
    """Assert velocity and slew-rate limits across the entire command trace."""
    assert np.all(cmds[:, 0] >= cfg.vx_min - 1e-9)
    assert np.all(cmds[:, 0] <= cfg.vx_max + 1e-9)
    assert np.all(cmds[:, 1] >= cfg.vy_min - 1e-9)
    assert np.all(cmds[:, 1] <= cfg.vy_max + 1e-9)
    assert np.all(cmds[:, 2] >= cfg.wz_min - 1e-9)
    assert np.all(cmds[:, 2] <= cfg.wz_max + 1e-9)

    if len(cmds) > 1:
        diffs = np.abs(np.diff(cmds, axis=0))
        assert np.all(diffs[:, 0] <= cfg.max_acc_x * dt + 1e-9)
        assert np.all(diffs[:, 1] <= cfg.max_acc_y * dt + 1e-9)
        assert np.all(diffs[:, 2] <= cfg.max_acc_yaw * dt + 1e-9)

    # First command from rest also obeys slew rate from 0.
    assert abs(cmds[0, 0]) <= cfg.max_acc_x * dt + 1e-9
    assert abs(cmds[0, 1]) <= cfg.max_acc_y * dt + 1e-9
    assert abs(cmds[0, 2]) <= cfg.max_acc_yaw * dt + 1e-9


def test_straight_goal_convergence_and_zero_cmd() -> None:
    """(a) Straight target (2.0, 0.0, 0.0) reaches goal and outputs zero cmd_vel."""
    cfg = PlannerConfig()
    planner = SE2LocalPlanner(cfg)
    planner.set_goal(2.0, 0.0, 0.0)

    sim = _simulate_closed_loop(planner, dt=0.02, max_time_s=25.0)
    final_pose = sim["final_pose"]
    assert sim["final_state"] == PlannerState.GOAL_REACHED
    assert math.hypot(final_pose[0] - 2.0, final_pose[1] - 0.0) < cfg.pos_tol
    assert abs(wrap_to_pi(final_pose[2] - 0.0)) < cfg.yaw_tol
    assert np.allclose(sim["final_cmd"], 0.0, atol=1e-6)
    _assert_bounds_and_slew(sim["cmds"], cfg, dt=0.02)


def test_turn_to_path_then_converge() -> None:
    """(b) Target requiring large turn enters TURN_TO_PATH first then converges."""
    cfg = PlannerConfig()
    planner = SE2LocalPlanner(cfg)
    planner.set_goal(0.0, 1.5, math.pi)

    sim = _simulate_closed_loop(planner, dt=0.02, max_time_s=35.0)
    states: list[PlannerState] = sim["states"]
    cmds: np.ndarray = sim["cmds"]
    final_pose = sim["final_pose"]

    assert states[0] == PlannerState.TURN_TO_PATH
    assert PlannerState.CRUISE_FOLLOW in states
    assert PlannerState.FINAL_DOCK in states
    assert sim["final_state"] == PlannerState.GOAL_REACHED

    # While turning in place on the very first step, linear velocities remain zero.
    assert abs(cmds[0, 0]) < 1e-9
    assert abs(cmds[0, 1]) < 1e-9
    assert abs(cmds[0, 2]) > 0.0

    assert math.hypot(final_pose[0] - 0.0, final_pose[1] - 1.5) < cfg.pos_tol
    assert abs(wrap_to_pi(final_pose[2] - math.pi)) < cfg.yaw_tol
    assert np.allclose(sim["final_cmd"], 0.0, atol=1e-6)
    _assert_bounds_and_slew(cmds, cfg, dt=0.02)


def test_multi_waypoint_l_route() -> None:
    """(c) Multi-waypoint L-route visits corners and reaches final pose."""
    cfg = PlannerConfig()
    planner = SE2LocalPlanner(cfg)
    waypoints = [
        Waypoint(1.8, 0.0, 0.0),
        Waypoint(1.8, 1.4, math.pi / 2.0),
        Waypoint(0.0, 1.4, math.pi),
    ]
    planner.set_waypoints(waypoints)

    sim = _simulate_closed_loop(planner, dt=0.02, max_time_s=45.0)
    poses: np.ndarray = sim["poses"]
    final_pose = sim["final_pose"]

    # Verify intermediate corners were passed closely.
    d_wp0 = np.min(np.hypot(poses[:, 0] - 1.8, poses[:, 1] - 0.0))
    d_wp1 = np.min(np.hypot(poses[:, 0] - 1.8, poses[:, 1] - 1.4))
    assert d_wp0 < cfg.pass_radius
    assert d_wp1 < cfg.pass_radius

    assert sim["final_state"] == PlannerState.GOAL_REACHED
    assert math.hypot(final_pose[0] - 0.0, final_pose[1] - 1.4) < cfg.pos_tol
    assert abs(wrap_to_pi(final_pose[2] - math.pi)) < cfg.yaw_tol
    assert np.allclose(sim["final_cmd"], 0.0, atol=1e-6)
    _assert_bounds_and_slew(sim["cmds"], cfg, dt=0.02)


def test_dead_ahead_circular_obstacle_avoidance() -> None:
    """(d) Dead-ahead circular obstacle is bypassed cleanly without collision."""
    cfg = PlannerConfig()
    planner = SE2LocalPlanner(cfg)
    obs = CircularObstacle(x=0.9, y=0.0, radius=0.22, margin=0.20)
    planner.set_obstacles([obs])
    planner.set_goal(2.0, 0.0, 0.0)

    sim = _simulate_closed_loop(planner, dt=0.02, max_time_s=35.0)
    poses: np.ndarray = sim["poses"]
    final_pose = sim["final_pose"]

    dists_to_obs = np.hypot(poses[:, 0] - obs.x, poses[:, 1] - obs.y)
    min_dist = float(np.min(dists_to_obs))
    assert min_dist > obs.radius + 0.05

    assert sim["final_state"] == PlannerState.GOAL_REACHED
    assert math.hypot(final_pose[0] - 2.0, final_pose[1] - 0.0) < cfg.pos_tol
    assert abs(wrap_to_pi(final_pose[2] - 0.0)) < cfg.yaw_tol
    assert np.allclose(sim["final_cmd"], 0.0, atol=1e-6)
    _assert_bounds_and_slew(sim["cmds"], cfg, dt=0.02)


def test_bounds_slew_watchdog_preview_and_cancel() -> None:
    """(e) Verify bounds, slew-rate clamping, stale-odom watchdog, preview, cancel."""
    cfg = PlannerConfig()
    planner = SE2LocalPlanner(cfg)
    planner.set_goal(3.0, 1.0, 0.5)

    # Preview path must return (N, 3) finite trajectory and not mutate live state.
    status_before = planner.status()
    preview = planner.sample_preview_path([0.0, 0.0], 0.0, horizon_s=2.5, step_dt=0.1)
    assert preview.shape == (25, 3)
    assert np.all(np.isfinite(preview))
    assert planner.status() == status_before

    # Ramp up a few steps, checking slew and bounds.
    dt = 0.02
    cmds = []
    for _ in range(25):
        cmd, state = planner.compute_cmd_vel([0.0, 0.0], 0.0, dt, odom_age_s=0.01)
        assert state in (PlannerState.CRUISE_FOLLOW, PlannerState.TURN_TO_PATH)
        cmds.append(cmd)
    _assert_bounds_and_slew(np.asarray(cmds), cfg, dt)

    # Stale odom watchdog immediately returns [0, 0, 0].
    cmd_stale, _ = planner.compute_cmd_vel(
        [0.0, 0.0], 0.0, dt, odom_age_s=cfg.max_odom_age_s + 0.05
    )
    assert np.array_equal(cmd_stale, np.zeros(3, dtype=np.float64))

    # Cancel transitions to IDLE and keeps commands zero.
    planner.cancel()
    assert planner.status()["state"] == PlannerState.IDLE.value
    cmd_idle, state_idle = planner.compute_cmd_vel([0.0, 0.0], 0.0, dt, odom_age_s=0.0)
    assert state_idle == PlannerState.IDLE
    assert np.allclose(cmd_idle, 0.0, atol=1e-9)


def _simulate_gated_nonlinear_plant(
    planner: SE2LocalPlanner,
    model: "SE2KinematicModel",
    start_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dt: float = 0.02,
    max_time_s: float = 35.0,
) -> dict[str, object]:
    """Simulate a realistic RPO gated nonlinear ZOH 50 Hz plant."""
    x, y, yaw = start_pose
    v = 0.0
    r = 0.0
    steps = int(round(max_time_s / dt))
    poses = np.zeros((steps + 1, 3), dtype=np.float64)
    poses[0] = [x, y, yaw]
    cmds = np.zeros((steps, 3), dtype=np.float64)
    states: list[PlannerState] = []

    settled_steps = 0
    used_steps = 0
    for k in range(steps):
        cmd, state = planner.compute_cmd_vel(
            [x, y], yaw, dt, odom_age_s=0.0, measured_vel_b=[v, 0.0, r]
        )
        cmds[k] = cmd
        states.append(state)
        v, r = model.step_zoh(v, r, float(cmd[0]), float(cmd[2]), dt)
        walking = abs(float(cmd[0])) >= min(model.u_on_plus, model.u_on_minus)
        vy = model.vy_ss(float(cmd[1]), walking=walking)
        c = math.cos(yaw)
        s = math.sin(yaw)
        x += (v * c - vy * s) * dt
        y += (v * s + vy * c) * dt
        yaw = wrap_to_pi(yaw + r * dt)
        poses[k + 1] = [x, y, yaw]
        used_steps = k + 1

        if (
            state == PlannerState.GOAL_REACHED
            and np.allclose(cmd, 0.0, atol=1e-6)
            and abs(v) < 1e-3
            and abs(r) < 1e-3
        ):
            settled_steps += 1
            if settled_steps >= 5:
                break
        else:
            settled_steps = 0

    return {
        "poses": poses[: used_steps + 1],
        "cmds": cmds[:used_steps],
        "states": states,
        "final_pose": poses[used_steps],
        "final_cmd": cmds[used_steps - 1],
        "final_state": states[-1],
    }


def test_kinematic_model_inverse_above_gates(tmp_path) -> None:
    """Verify SE2KinematicModel inverse servos stay cleanly above deadzone gates."""
    import json
    from roboparty_legged_nav.kinematic_model import SE2KinematicModel

    model = SE2KinematicModel.default_rpo()
    json_file = tmp_path / "rpo_se2_model.json"
    json_file.write_text(json.dumps(model.to_dict()), encoding="utf-8")
    loaded = SE2KinematicModel.from_json(json_file)
    assert math.isclose(loaded.u_on_plus, model.u_on_plus, abs_tol=1e-9)
    loaded_def = SE2KinematicModel.load_default()
    assert loaded_def.schema == "rpo_se2_kinematic_model_v1"
    assert 0.15 < model.u_on_plus < 0.22
    assert 0.08 < model.u_on_minus < 0.16
    assert 0.20 < model.w_on_inplace < 0.30
    assert 0.12 < model.vy_on_inplace < 0.22

    # Zero demands map to zero
    assert model.inverse_vx(0.0) == 0.0
    assert model.inverse_wz(0.0, walking=False) == 0.0

    # Nonzero forward/backward demands never fall inside deadzones
    for v_des in (0.02, 0.10, 0.20, 0.45):
        u_x = model.inverse_vx(v_des)
        assert u_x >= model.u_on_plus + 0.008 - 1e-9
    for v_des in (-0.02, -0.10, -0.25):
        u_x = model.inverse_vx(v_des)
        assert u_x <= -(model.u_on_minus + 0.008) + 1e-9

    # In-place turn demands stay above w_on_inplace + 0.015
    for r_des in (0.03, -0.05, 0.20, -0.50):
        u_w = model.inverse_wz(r_des, walking=False)
        assert abs(u_w) >= model.w_on_inplace + 0.015 - 1e-9
        assert math.copysign(1.0, u_w) == math.copysign(1.0, r_des)

    # In-place lateral demands stay above vy_on_inplace + 0.008
    u_y_inplace = model.inverse_vy(0.05, vx_des=0.0, walking=False)
    assert abs(u_y_inplace) >= model.vy_on_inplace + 0.008 - 1e-9

    # Drift compensation only triggers when significant (> 1.5 * std) while walking fast
    d = model.to_dict()
    d["lateral"]["b_vy"] = 0.03
    d["lateral"]["b_vy_std"] = 0.01
    m_drift = SE2KinematicModel.from_dict(d)
    assert m_drift.inverse_vy(0.0, vx_des=0.10, walking=True) == 0.0
    assert m_drift.inverse_vy(0.0, vx_des=0.30, walking=True) < -0.02

    # ZOH step and d_stop monotonicity
    assert model.d_stop(0.30) > model.d_stop(0.15) > 0.0
    v1, r1 = model.step_zoh(0.0, 0.0, 0.30, 0.20, 0.02)
    assert 0.0 < v1 < model.v_ss(0.30)
    assert 0.0 < r1 < model.r_ss(0.20, walking=True)


def test_gated_nonlinear_plant_forward_3m() -> None:
    """RPO gated nonlinear 50 Hz plant achieves < 6 cm, < 3 deg on forward_3m."""
    from roboparty_legged_nav.kinematic_model import SE2KinematicModel

    model = SE2KinematicModel.default_rpo()
    cfg = PlannerConfig(vx_max=0.55, max_acc_x=1.2)
    planner = SE2LocalPlanner(cfg, kinematic_model=model)
    wp = planner.set_preset_goal("forward_3m", [0.0, 0.0], 0.0)
    assert math.isclose(wp.x, 3.0, abs_tol=1e-6)
    assert math.isclose(wp.y, 0.0, abs_tol=1e-6)

    sim = _simulate_gated_nonlinear_plant(planner, model, dt=0.02, max_time_s=25.0)
    final_pose = sim["final_pose"]
    assert sim["final_state"] == PlannerState.GOAL_REACHED
    assert math.hypot(final_pose[0] - 3.0, final_pose[1] - 0.0) < 0.06
    assert abs(wrap_to_pi(final_pose[2] - 0.0)) < math.radians(3.0)


def test_gated_nonlinear_plant_left45_3m() -> None:
    """RPO gated nonlinear 50 Hz plant achieves < 6 cm, < 3 deg on left45_3m."""
    from roboparty_legged_nav.kinematic_model import SE2KinematicModel

    model = SE2KinematicModel.default_rpo()
    cfg = PlannerConfig(vx_max=0.55, max_acc_x=1.2)
    planner = SE2LocalPlanner(cfg, kinematic_model=model)
    wp = planner.set_preset_goal("left45_3m", [0.0, 0.0], 0.0)
    expected_xy = 3.0 * math.cos(math.pi / 4.0)
    assert math.isclose(wp.x, expected_xy, abs_tol=1e-4)
    assert math.isclose(wp.y, expected_xy, abs_tol=1e-4)

    sim = _simulate_gated_nonlinear_plant(planner, model, dt=0.02, max_time_s=30.0)
    final_pose = sim["final_pose"]
    assert PlannerState.TURN_TO_PATH in sim["states"]
    assert sim["final_state"] == PlannerState.GOAL_REACHED
    assert math.hypot(final_pose[0] - expected_xy, final_pose[1] - expected_xy) < 0.06
    assert abs(wrap_to_pi(final_pose[2] - math.pi / 4.0)) < math.radians(3.0)


def test_mpc5_tracker_quintic_scurve() -> None:
    """MPC5Tracker tracks a 6 m quintic S-curve under ZOH dynamics within < 5 cm RMSE."""
    from roboparty_legged_nav.kinematic_model import SE2KinematicModel
    from roboparty_legged_nav.mpc5_tracker import MPC5Tracker, quintic_path

    model = SE2KinematicModel.default_rpo()
    path = quintic_path([[0.0, 0.0], [2.0, 0.0], [4.0, 1.2], [6.0, 1.2]], ds=0.02)
    tracker = MPC5Tracker(path, model=model, v_max=0.50, u_max=0.55, w_max=0.70)

    dt = 0.02
    x, y, psi, v, r = 0.0, 0.0, 0.0, 0.0, 0.0
    lat_errors: list[float] = []
    latched = False
    goal = path[-1]

    for k in range(int(30.0 / dt)):
        t = k * dt
        dist = math.hypot(float(goal[0]) - x, float(goal[1]) - y)
        if not latched and tracker.should_latch(dist):
            latched = True
        if latched:
            u_x, u_w = 0.0, 0.0
        else:
            u_x, _, u_w = tracker(t, x, y, psi, v=v, r=r)
            _, e = tracker.ref.project(x, y)
            lat_errors.append(e)

        v, r = model.step_zoh(v, r, u_x, u_w, dt)
        x += v * math.cos(psi) * dt
        y += v * math.sin(psi) * dt
        psi = wrap_to_pi(psi + r * dt)

        if latched and abs(v) < 1e-3:
            break

    rmse_lat = float(np.sqrt(np.mean(np.square(lat_errors))))
    arrival_err = math.hypot(float(goal[0]) - x, float(goal[1]) - y)
    assert latched
    assert rmse_lat < 0.05
    assert arrival_err < 0.08


def test_mpc5_stanley_fallback_without_scipy(monkeypatch) -> None:
    """Verify pure-NumPy Stanley fallback works when scipy.optimize.minimize is absent."""
    import roboparty_legged_nav.mpc5_tracker as mpc_mod
    from roboparty_legged_nav.kinematic_model import SE2KinematicModel

    monkeypatch.setattr(mpc_mod, "minimize", None)
    model = SE2KinematicModel.default_rpo()
    path = mpc_mod.quintic_path([[0.0, 0.0], [2.0, 0.0], [4.0, 1.2], [6.0, 1.2]], ds=0.02)
    tracker = mpc_mod.MPC5Tracker(path, model=model, v_max=0.50, u_max=0.55, w_max=0.70)

    dt = 0.02
    x, y, psi, v, r = 0.0, 0.0, 0.0, 0.0, 0.0
    lat_errors: list[float] = []
    latched = False
    goal = path[-1]

    for k in range(int(30.0 / dt)):
        t = k * dt
        dist = math.hypot(float(goal[0]) - x, float(goal[1]) - y)
        if not latched and tracker.should_latch(dist):
            latched = True
        if latched:
            u_x, u_w = 0.0, 0.0
        else:
            u_x, _, u_w = tracker(t, x, y, psi)
            _, e = tracker.ref.project(x, y)
            lat_errors.append(e)

        v, r = model.step_zoh(v, r, u_x, u_w, dt)
        x += v * math.cos(psi) * dt
        y += v * math.sin(psi) * dt
        psi = wrap_to_pi(psi + r * dt)

        if latched and abs(v) < 1e-3:
            break

    rmse_lat = float(np.sqrt(np.mean(np.square(lat_errors))))
    arrival_err = math.hypot(float(goal[0]) - x, float(goal[1]) - y)
    assert latched
    assert rmse_lat < 0.05
    assert arrival_err < 0.08
