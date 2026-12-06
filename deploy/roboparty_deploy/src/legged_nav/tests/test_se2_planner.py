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
