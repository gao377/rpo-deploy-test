"""Pure Python + NumPy SE(2) local planner for the RPO humanoid robot."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable, Sequence

import numpy as np


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians to (-pi, pi]."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


@dataclass(frozen=True)
class Waypoint:
    """SE(2) target waypoint in world frame."""

    x: float
    y: float
    yaw: float = 0.0


@dataclass(frozen=True)
class CircularObstacle:
    """2D circular obstacle with safety margin in world frame."""

    x: float
    y: float
    radius: float
    margin: float = 0.25


@dataclass
class PlannerConfig:
    """Configuration for SE2LocalPlanner tuned for RPO policy.onnx limits."""

    # Velocity bounds in body frame (m/s, m/s, rad/s)
    vx_min: float = -0.30
    vx_max: float = 0.45
    vy_min: float = -0.20
    vy_max: float = 0.20
    wz_min: float = -0.60
    wz_max: float = 0.60

    # Slew-rate limits (m/s^2, m/s^2, rad/s^2)
    max_acc_x: float = 0.55
    max_acc_y: float = 0.40
    max_acc_yaw: float = 1.10

    # Motion gains
    cruise_speed: float = 0.35
    k_cruise_xy: float = 0.90
    k_dock_xy: float = 1.20
    k_yaw: float = 1.40
    min_heading_scale: float = 0.15

    # Waypoint & docking tolerances
    pass_radius: float = 0.18
    dock_radius: float = 0.24
    dock_exit_radius: float = 0.32
    pos_tol: float = 0.08
    yaw_tol: float = 0.07
    goal_reenter_pos_tol: float = 0.14
    goal_reenter_yaw_tol: float = 0.15

    # Turn-in-place hysteresis (rad)
    turn_start_rad: float = 0.65
    turn_stop_rad: float = 0.22

    # Circular obstacle avoidance
    obs_influence_m: float = 0.55
    obs_repulse_gain: float = 0.65
    obs_swirl_gain: float = 0.95

    # Odometry watchdog
    max_odom_age_s: float = 0.25


class PlannerState(str, Enum):
    """Finite-state machine states for SE(2) navigation."""

    IDLE = "IDLE"
    TURN_TO_PATH = "TURN_TO_PATH"
    CRUISE_FOLLOW = "CRUISE_FOLLOW"
    FINAL_DOCK = "FINAL_DOCK"
    GOAL_REACHED = "GOAL_REACHED"


class SE2LocalPlanner:
    """Pure Python + NumPy SE(2) waypoint follower with obstacle avoidance."""

    def __init__(self, config: PlannerConfig | None = None) -> None:
        self.config = config if config is not None else PlannerConfig()
        self._waypoints: list[Waypoint] = []
        self._obstacles: list[CircularObstacle] = []
        self._wp_idx: int = 0
        self._state: PlannerState = PlannerState.IDLE
        self._in_turn: bool = False
        self._prev_cmd: np.ndarray = np.zeros(3, dtype=np.float64)
        self._obs_swirl_sign: dict[int, float] = {}

    def set_goal(self, x: float, y: float, yaw: float = 0.0) -> None:
        """Set a single SE(2) goal pose."""
        self.set_waypoints([Waypoint(float(x), float(y), wrap_to_pi(float(yaw)))])

    def set_waypoints(self, waypoints: Iterable[Waypoint]) -> None:
        """Replace active waypoint list and reset progression."""
        self._waypoints = [
            Waypoint(float(wp.x), float(wp.y), wrap_to_pi(float(wp.yaw)))
            for wp in waypoints
        ]
        self._wp_idx = 0
        self._in_turn = False
        self._obs_swirl_sign.clear()
        if not self._waypoints:
            self._state = PlannerState.IDLE
        else:
            self._state = PlannerState.CRUISE_FOLLOW

    def set_obstacles(self, obstacles: Iterable[CircularObstacle]) -> None:
        """Set circular obstacles in world frame."""
        self._obstacles = [
            CircularObstacle(
                float(obs.x),
                float(obs.y),
                max(0.0, float(obs.radius)),
                max(0.0, float(obs.margin)),
            )
            for obs in obstacles
        ]
        self._obs_swirl_sign.clear()

    def cancel(self) -> None:
        """Cancel active navigation and reset to IDLE."""
        self._waypoints.clear()
        self._wp_idx = 0
        self._in_turn = False
        self._obs_swirl_sign.clear()
        self._state = PlannerState.IDLE

    def status(self) -> dict[str, object]:
        """Return diagnostic snapshot of planner state."""
        active_target = None
        if 0 <= self._wp_idx < len(self._waypoints):
            wp = self._waypoints[self._wp_idx]
            active_target = {"x": wp.x, "y": wp.y, "yaw": wp.yaw}
        return {
            "state": self._state.value,
            "waypoint_index": self._wp_idx,
            "num_waypoints": len(self._waypoints),
            "prev_cmd": self._prev_cmd.tolist(),
            "num_obstacles": len(self._obstacles),
            "active_target": active_target,
        }

    def _velocity_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        lower = np.array([cfg.vx_min, cfg.vy_min, cfg.wz_min], dtype=np.float64)
        upper = np.array([cfg.vx_max, cfg.vy_max, cfg.wz_max], dtype=np.float64)
        return lower, upper

    def _apply_limits(self, raw_cmd: np.ndarray, dt: float) -> np.ndarray:
        cfg = self.config
        lower, upper = self._velocity_bounds()
        clamped = np.clip(raw_cmd, lower, upper)
        dt_safe = max(float(dt), 1e-4)
        max_delta = np.array(
            [
                cfg.max_acc_x * dt_safe,
                cfg.max_acc_y * dt_safe,
                cfg.max_acc_yaw * dt_safe,
            ],
            dtype=np.float64,
        )
        delta = np.clip(clamped - self._prev_cmd, -max_delta, max_delta)
        cmd = np.clip(self._prev_cmd + delta, lower, upper)
        self._prev_cmd = cmd.copy()
        return cmd

    def _compute_world_desired_vel(
        self, pos_xy: np.ndarray, target_xy: np.ndarray
    ) -> np.ndarray:
        """Compute desired world-frame velocity with obstacle repulsion + swirl."""
        cfg = self.config
        to_target = target_xy - pos_xy
        d_target = float(np.linalg.norm(to_target))
        if d_target < 1e-6:
            return np.zeros(2, dtype=np.float64)

        dir_to_target = to_target / d_target
        speed_mag = min(cfg.cruise_speed, cfg.k_cruise_xy * max(d_target, 0.15))
        speed_mag = max(speed_mag, 0.12)
        v_nom = speed_mag * dir_to_target
        v_avoid = np.zeros(2, dtype=np.float64)

        for idx, obs in enumerate(self._obstacles):
            obs_xy = np.array([obs.x, obs.y], dtype=np.float64)
            from_obs = pos_xy - obs_xy
            d_obs = float(np.linalg.norm(from_obs))
            r_safe = obs.radius + obs.margin
            d_infl = r_safe + cfg.obs_influence_m

            if d_obs >= d_infl:
                self._obs_swirl_sign.pop(idx, None)
                continue

            if d_obs < 1e-6:
                n_r = np.array([0.0, 1.0], dtype=np.float64)
            else:
                n_r = from_obs / d_obs

            to_obs = -from_obs
            proj = float(np.dot(to_obs, dir_to_target))
            t_seg = min(max(proj, 0.0), d_target)
            closest_pt = pos_xy + t_seg * dir_to_target
            seg_dist = float(np.linalg.norm(obs_xy - closest_pt))

            # Ignore obstacles that lie well outside the target segment unless too close.
            if d_obs >= r_safe and (seg_dist >= d_infl or proj < -0.25 * max(obs.radius, 0.1)):
                self._obs_swirl_sign.pop(idx, None)
                continue

            # Latch tangential direction (+1 = CW / pass left, -1 = CCW / pass right)
            # so symmetric dead-ahead obstacles never oscillate.
            if idx not in self._obs_swirl_sign:
                cross = float(
                    dir_to_target[0] * to_obs[1] - dir_to_target[1] * to_obs[0]
                )
                # cross > 0 means obstacle is left of path -> pass on right (CCW, -1)
                self._obs_swirl_sign[idx] = -1.0 if cross > 1e-6 else 1.0
            swirl_sign = self._obs_swirl_sign[idx]

            # CW tangent [n_r_y, -n_r_x] routes around +y (left of +x path);
            # CCW tangent [-n_r_y, n_r_x] routes around -y (right of +x path).
            t_swirl = swirl_sign * np.array([n_r[1], -n_r[0]], dtype=np.float64)

            denom = max(d_infl - r_safe, 1e-3)
            w = float(np.clip((d_infl - d_obs) / denom, 0.0, 1.5))

            if proj < 0.0 and d_obs >= r_safe:
                fade_span = max(0.25 * max(obs.radius, 0.1), 1e-3)
                proj_fade = float(np.clip((proj + fade_span) / fade_span, 0.0, 1.0))
            else:
                proj_fade = 1.0

            w_swirl = w * proj_fade

            # Cancel inward nominal velocity component pushing toward obstacle.
            inward = float(np.dot(v_nom, -n_r))
            if inward > 0.0:
                v_nom = v_nom + min(1.0, w_swirl) * inward * n_r

            # Radial repulsion grows sharply inside safety margin.
            penetration = max(0.0, (r_safe + 0.10 - d_obs) / max(0.10, 1e-3))
            repulse_mag = cfg.obs_repulse_gain * speed_mag * (0.25 * w + penetration)
            swirl_mag = cfg.obs_swirl_gain * speed_mag * w_swirl
            v_avoid = v_avoid + repulse_mag * n_r + swirl_mag * t_swirl

        v_des = v_nom + v_avoid
        v_norm = float(np.linalg.norm(v_des))
        if v_norm > speed_mag:
            v_des = v_des * (speed_mag / v_norm)
        return v_des

    def compute_cmd_vel(
        self,
        pos_xy: Sequence[float] | np.ndarray,
        yaw: float,
        dt: float,
        odom_age_s: float = 0.0,
    ) -> tuple[np.ndarray, PlannerState]:
        """Compute slew-limited body velocity [vx, vy, wz] and update state."""
        cfg = self.config
        if float(odom_age_s) > cfg.max_odom_age_s:
            self._prev_cmd = np.zeros(3, dtype=np.float64)
            return np.zeros(3, dtype=np.float64), self._state

        if self._state == PlannerState.IDLE or not self._waypoints:
            self._state = PlannerState.IDLE
            cmd = self._apply_limits(np.zeros(3, dtype=np.float64), dt)
            return cmd, self._state

        pos = np.asarray(pos_xy, dtype=np.float64).reshape(2)
        yaw_rad = wrap_to_pi(float(yaw))

        # Advance through intermediate waypoints when within pass_radius.
        while self._wp_idx < len(self._waypoints) - 1:
            wp = self._waypoints[self._wp_idx]
            dist_wp = float(math.hypot(wp.x - pos[0], wp.y - pos[1]))
            if dist_wp < cfg.pass_radius:
                self._wp_idx += 1
                self._obs_swirl_sign.clear()
                if self._state == PlannerState.FINAL_DOCK:
                    self._state = PlannerState.CRUISE_FOLLOW
            else:
                break

        target = self._waypoints[self._wp_idx]
        is_final = self._wp_idx == len(self._waypoints) - 1
        err_w = np.array([target.x - pos[0], target.y - pos[1]], dtype=np.float64)
        dist = float(np.linalg.norm(err_w))
        yaw_err_final = wrap_to_pi(target.yaw - yaw_rad)

        # Hysteresis for GOAL_REACHED and FINAL_DOCK on final waypoint.
        if is_final:
            if self._state == PlannerState.GOAL_REACHED:
                if (
                    dist <= cfg.goal_reenter_pos_tol
                    and abs(yaw_err_final) <= cfg.goal_reenter_yaw_tol
                ):
                    cmd = self._apply_limits(np.zeros(3, dtype=np.float64), dt)
                    return cmd, self._state
                self._state = PlannerState.FINAL_DOCK

            if dist < cfg.pos_tol and abs(yaw_err_final) < cfg.yaw_tol:
                self._state = PlannerState.GOAL_REACHED
                self._in_turn = False
                cmd = self._apply_limits(np.zeros(3, dtype=np.float64), dt)
                return cmd, self._state

            if self._state == PlannerState.FINAL_DOCK:
                if dist > cfg.dock_exit_radius:
                    self._state = PlannerState.CRUISE_FOLLOW
            elif dist < cfg.dock_radius:
                self._state = PlannerState.FINAL_DOCK
                self._in_turn = False

        c = math.cos(yaw_rad)
        s = math.sin(yaw_rad)

        if self._state == PlannerState.FINAL_DOCK:
            err_b_x = c * err_w[0] + s * err_w[1]
            err_b_y = -s * err_w[0] + c * err_w[1]
            raw_cmd = np.array(
                [
                    cfg.k_dock_xy * err_b_x,
                    cfg.k_dock_xy * err_b_y,
                    cfg.k_yaw * yaw_err_final,
                ],
                dtype=np.float64,
            )
            cmd = self._apply_limits(raw_cmd, dt)
            return cmd, self._state

        # CRUISE_FOLLOW / TURN_TO_PATH
        target_xy = np.array([target.x, target.y], dtype=np.float64)
        v_des_w = self._compute_world_desired_vel(pos, target_xy)
        v_des_norm = float(np.linalg.norm(v_des_w))
        desired_heading = (
            math.atan2(v_des_w[1], v_des_w[0]) if v_des_norm > 1e-6 else target.yaw
        )
        heading_err = wrap_to_pi(desired_heading - yaw_rad)

        if dist >= cfg.dock_radius:
            if self._in_turn:
                if abs(heading_err) < cfg.turn_stop_rad:
                    self._in_turn = False
            elif abs(heading_err) > cfg.turn_start_rad:
                self._in_turn = True
        else:
            self._in_turn = False

        if self._in_turn:
            self._state = PlannerState.TURN_TO_PATH
            raw_cmd = np.array(
                [0.0, 0.0, cfg.k_yaw * heading_err],
                dtype=np.float64,
            )
        else:
            self._state = PlannerState.CRUISE_FOLLOW
            vx_b = c * v_des_w[0] + s * v_des_w[1]
            vy_b = -s * v_des_w[0] + c * v_des_w[1]
            heading_scale = max(cfg.min_heading_scale, math.cos(heading_err))
            raw_cmd = np.array(
                [
                    vx_b * heading_scale,
                    vy_b,
                    cfg.k_yaw * heading_err,
                ],
                dtype=np.float64,
            )

        cmd = self._apply_limits(raw_cmd, dt)
        return cmd, self._state

    def sample_preview_path(
        self,
        pos_xy: Sequence[float] | np.ndarray,
        yaw: float,
        horizon_s: float = 2.5,
        step_dt: float = 0.1,
    ) -> np.ndarray:
        """Roll out predicted SE(2) trajectory (N, 3) without mutating live state."""
        step_dt_safe = max(float(step_dt), 1e-2)
        num_steps = max(1, int(round(max(float(horizon_s), step_dt_safe) / step_dt_safe)))
        sim_planner = copy.deepcopy(self)
        x = float(pos_xy[0])
        y = float(pos_xy[1])
        theta = wrap_to_pi(float(yaw))

        poses = np.zeros((num_steps, 3), dtype=np.float64)
        for i in range(num_steps):
            poses[i, 0] = x
            poses[i, 1] = y
            poses[i, 2] = theta
            cmd, state = sim_planner.compute_cmd_vel(
                [x, y], theta, step_dt_safe, odom_age_s=0.0
            )
            if state in (PlannerState.IDLE, PlannerState.GOAL_REACHED) and np.allclose(
                cmd, 0.0, atol=1e-4
            ):
                if i + 1 < num_steps:
                    poses[i + 1 :, 0] = x
                    poses[i + 1 :, 1] = y
                    poses[i + 1 :, 2] = theta
                break
            c = math.cos(theta)
            s = math.sin(theta)
            x += (cmd[0] * c - cmd[1] * s) * step_dt_safe
            y += (cmd[0] * s + cmd[1] * c) * step_dt_safe
            theta = wrap_to_pi(theta + cmd[2] * step_dt_safe)

        return poses
