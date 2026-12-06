"""Pure Python + NumPy SE(2) local planner for the RPO humanoid robot."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np

if TYPE_CHECKING:
    from roboparty_legged_nav.kinematic_model import SE2KinematicModel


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

    def __init__(
        self,
        config: PlannerConfig | None = None,
        kinematic_model: SE2KinematicModel | None = None,
    ) -> None:
        self.config = config if config is not None else PlannerConfig()
        self.kinematic_model = kinematic_model
        self._waypoints: list[Waypoint] = []
        self._obstacles: list[CircularObstacle] = []
        self._wp_idx: int = 0
        self._state: PlannerState = PlannerState.IDLE
        self._in_turn: bool = False
        self._prev_cmd: np.ndarray = np.zeros(3, dtype=np.float64)
        self._obs_swirl_sign: dict[int, float] = {}
        self._seg_start_xy: np.ndarray | None = None
        self._v_est: float = 0.0
        self._r_est: float = 0.0
        self._coasting: bool = False

    def set_goal(self, x: float, y: float, yaw: float = 0.0) -> None:
        """Set a single SE(2) goal pose."""
        self.set_waypoints([Waypoint(float(x), float(y), wrap_to_pi(float(yaw)))])

    def set_relative_goal(
        self,
        pos_xy: Sequence[float] | np.ndarray,
        yaw: float,
        distance_m: float,
        bearing_offset_rad: float = 0.0,
        final_yaw_offset_rad: float | None = None,
    ) -> Waypoint:
        """Set a goal relative to current pose and return the generated Waypoint."""
        pos = np.asarray(pos_xy, dtype=np.float64).reshape(2)
        yaw_rad = wrap_to_pi(float(yaw))
        world_bearing = wrap_to_pi(yaw_rad + float(bearing_offset_rad))
        gx = float(pos[0] + float(distance_m) * math.cos(world_bearing))
        gy = float(pos[1] + float(distance_m) * math.sin(world_bearing))
        yaw_off = (
            float(bearing_offset_rad)
            if final_yaw_offset_rad is None
            else float(final_yaw_offset_rad)
        )
        gyaw = wrap_to_pi(yaw_rad + yaw_off)
        wp = Waypoint(gx, gy, gyaw)
        self.set_waypoints([wp])
        self._seg_start_xy = pos.copy()
        return wp

    def set_preset_goal(
        self,
        preset_name: str,
        pos_xy: Sequence[float] | np.ndarray,
        yaw: float,
    ) -> Waypoint:
        """Set a named preset relative goal ('forward_3m' or 'left45_3m')."""
        if preset_name == "forward_3m":
            return self.set_relative_goal(
                pos_xy,
                yaw,
                distance_m=3.0,
                bearing_offset_rad=0.0,
                final_yaw_offset_rad=0.0,
            )
        if preset_name == "left45_3m":
            return self.set_relative_goal(
                pos_xy,
                yaw,
                distance_m=3.0,
                bearing_offset_rad=math.pi / 4.0,
                final_yaw_offset_rad=math.pi / 4.0,
            )
        raise ValueError(f"Unknown preset goal: {preset_name!r}")

    def set_waypoints(self, waypoints: Iterable[Waypoint]) -> None:
        """Replace active waypoint list and reset progression."""
        self._waypoints = [
            Waypoint(float(wp.x), float(wp.y), wrap_to_pi(float(wp.yaw)))
            for wp in waypoints
        ]
        self._wp_idx = 0
        self._in_turn = False
        self._obs_swirl_sign.clear()
        self._seg_start_xy = None
        self._v_est = 0.0
        self._r_est = 0.0
        self._coasting = False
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
        self._seg_start_xy = None
        self._v_est = 0.0
        self._r_est = 0.0
        self._coasting = False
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

    def _apply_limits_model(self, raw_cmd: np.ndarray, dt: float) -> np.ndarray:
        """Slew-rate limiter with deadzone takeoff kick and clean standstill drop."""
        assert self.kinematic_model is not None
        model = self.kinematic_model
        cfg = self.config
        lower, upper = self._velocity_bounds()
        clamped = np.clip(raw_cmd, lower, upper)
        dt_safe = max(float(dt), 1e-4)
        max_dx = cfg.max_acc_x * dt_safe
        max_dy = cfg.max_acc_y * dt_safe
        max_dw = cfg.max_acc_yaw * dt_safe

        # Longitudinal command with deadzone kick on takeoff and instant cut to 0
        vx_tgt = float(clamped[0])
        vx_prev = float(self._prev_cmd[0])
        if abs(vx_tgt) < 1e-4:
            vx_next = 0.0
        elif abs(vx_prev) < 1e-4 and vx_tgt >= model.u_on_plus:
            vx_next = min(vx_tgt, max(model.u_on_plus + 0.01, max_dx))
        elif abs(vx_prev) < 1e-4 and vx_tgt <= -model.u_on_minus:
            vx_next = max(vx_tgt, -max(model.u_on_minus + 0.01, max_dx))
        else:
            vx_next = vx_prev + float(np.clip(vx_tgt - vx_prev, -max_dx, max_dx))

        vy_prev = float(self._prev_cmd[1])
        vy_next = vy_prev + float(np.clip(float(clamped[1]) - vy_prev, -max_dy, max_dy))

        wz_tgt = float(clamped[2])
        wz_prev = float(self._prev_cmd[2])
        in_place = abs(vx_next) < 1e-4
        if in_place and abs(wz_tgt) < 1e-4:
            wz_next = 0.0
        elif in_place and abs(wz_prev) < 1e-4 and abs(wz_tgt) >= model.w_on_inplace:
            kick_w = min(abs(wz_tgt), max(model.w_on_inplace + 0.015, max_dw))
            wz_next = math.copysign(kick_w, wz_tgt)
        else:
            wz_next = wz_prev + float(np.clip(wz_tgt - wz_prev, -max_dw, max_dw))

        cmd = np.clip(
            np.array([vx_next, vy_next, wz_next], dtype=np.float64), lower, upper
        )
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
        measured_vel_b: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, PlannerState]:
        """Compute slew-limited body velocity [vx, vy, wz] and update state."""
        cfg = self.config
        if float(odom_age_s) > cfg.max_odom_age_s:
            self._prev_cmd = np.zeros(3, dtype=np.float64)
            self._v_est = 0.0
            self._r_est = 0.0
            self._coasting = False
            return np.zeros(3, dtype=np.float64), self._state

        if self._state == PlannerState.IDLE or not self._waypoints:
            self._state = PlannerState.IDLE
            cmd = self._apply_limits(np.zeros(3, dtype=np.float64), dt)
            self._v_est = 0.0
            self._r_est = 0.0
            self._coasting = False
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
                self._seg_start_xy = pos.copy()
                if self._state == PlannerState.FINAL_DOCK:
                    self._state = PlannerState.CRUISE_FOLLOW
            else:
                break

        if self._seg_start_xy is None:
            self._seg_start_xy = pos.copy()

        if self.kinematic_model is not None:
            return self._compute_cmd_vel_model(
                pos, yaw_rad, dt, measured_vel_b=measured_vel_b
            )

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

    def _finish_model_cmd(
        self, cmd: np.ndarray, dt: float, has_meas: bool
    ) -> np.ndarray:
        """Advance internal ZOH velocity estimate when measured_vel_b is absent."""
        assert self.kinematic_model is not None
        if not has_meas:
            self._v_est, self._r_est = self.kinematic_model.step_zoh(
                self._v_est, self._r_est, float(cmd[0]), float(cmd[2]), dt
            )
        return cmd

    def _compute_cmd_vel_model(
        self,
        pos: np.ndarray,
        yaw_rad: float,
        dt: float,
        measured_vel_b: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, PlannerState]:
        """Model-matched SE(2) control using SE2KinematicModel gates, ZOH, and Stanley."""
        assert self.kinematic_model is not None
        model = self.kinematic_model
        cfg = self.config
        has_meas = measured_vel_b is not None
        if measured_vel_b is not None:
            vel_arr = np.asarray(measured_vel_b, dtype=np.float64).ravel()
            if len(vel_arr) >= 1:
                self._v_est = float(vel_arr[0])
            if len(vel_arr) >= 3:
                self._r_est = float(vel_arr[2])

        target = self._waypoints[self._wp_idx]
        is_final = self._wp_idx == len(self._waypoints) - 1
        err_w = np.array([target.x - pos[0], target.y - pos[1]], dtype=np.float64)
        dist = float(np.linalg.norm(err_w))
        yaw_err_final = wrap_to_pi(target.yaw - yaw_rad)
        yaw_tol_model = min(cfg.yaw_tol, 0.035)
        d_coast = model.d_stop(max(self._v_est, 0.0))
        r_latch = max(d_coast, 0.03)

        if is_final:
            if self._state == PlannerState.GOAL_REACHED:
                if (
                    dist <= cfg.goal_reenter_pos_tol
                    and abs(yaw_err_final) <= cfg.goal_reenter_yaw_tol
                ):
                    self._prev_cmd = np.zeros(3, dtype=np.float64)
                    cmd = self._finish_model_cmd(
                        np.zeros(3, dtype=np.float64), dt, has_meas
                    )
                    return cmd, self._state
                self._state = PlannerState.FINAL_DOCK
                self._coasting = False

            if (
                dist < cfg.pos_tol
                and abs(yaw_err_final) <= yaw_tol_model
                and abs(self._v_est) <= 0.03
                and abs(self._r_est) <= 0.05
            ):
                self._state = PlannerState.GOAL_REACHED
                self._in_turn = False
                self._coasting = False
                self._prev_cmd = np.zeros(3, dtype=np.float64)
                cmd = self._finish_model_cmd(
                    np.zeros(3, dtype=np.float64), dt, has_meas
                )
                return cmd, self._state

            if not self._coasting and dist <= r_latch and abs(self._v_est) > 0.03:
                self._coasting = True
                self._state = PlannerState.FINAL_DOCK
                self._in_turn = False

            if self._coasting:
                if abs(self._v_est) > 0.03:
                    self._prev_cmd = np.zeros(3, dtype=np.float64)
                    cmd = self._finish_model_cmd(
                        np.zeros(3, dtype=np.float64), dt, has_meas
                    )
                    return cmd, PlannerState.FINAL_DOCK
                self._coasting = False

            if dist < cfg.pos_tol and abs(self._v_est) <= 0.03:
                self._state = PlannerState.FINAL_DOCK
                self._in_turn = False
                if abs(yaw_err_final) > yaw_tol_model:
                    u_w = model.inverse_wz(
                        cfg.k_yaw * yaw_err_final,
                        walking=False,
                        deadband=1e-3,
                        wz_max=cfg.wz_max,
                    )
                    cmd = self._apply_limits_model(
                        np.array([0.0, 0.0, u_w], dtype=np.float64), dt
                    )
                else:
                    self._prev_cmd = np.zeros(3, dtype=np.float64)
                    cmd = np.zeros(3, dtype=np.float64)
                return self._finish_model_cmd(cmd, dt, has_meas), self._state

            if self._state == PlannerState.FINAL_DOCK:
                if dist > cfg.dock_exit_radius:
                    self._state = PlannerState.CRUISE_FOLLOW
                else:
                    direct_h = (
                        math.atan2(err_w[1], err_w[0]) if dist > 1e-6 else target.yaw
                    )
                    h_err = wrap_to_pi(direct_h - yaw_rad)
                    if abs(h_err) > 0.35:
                        u_w = model.inverse_wz(
                            cfg.k_yaw * h_err,
                            walking=False,
                            deadband=1e-3,
                            wz_max=cfg.wz_max,
                        )
                        raw_cmd = np.array([0.0, 0.0, u_w], dtype=np.float64)
                    else:
                        v_creep = min(
                            model.recommended_v_entry,
                            max(0.12, cfg.k_dock_xy * dist),
                        )
                        u_x = model.inverse_vx(
                            v_creep, vx_max=cfg.vx_max, vx_min=cfg.vx_min
                        )
                        u_w = model.inverse_wz(
                            cfg.k_yaw * h_err, walking=True, wz_max=cfg.wz_max
                        )
                        raw_cmd = np.array([u_x, 0.0, u_w], dtype=np.float64)
                    cmd = self._apply_limits_model(raw_cmd, dt)
                    return self._finish_model_cmd(cmd, dt, has_meas), self._state

        # CRUISE_FOLLOW / TURN_TO_PATH
        target_xy = np.array([target.x, target.y], dtype=np.float64)
        v_entry = model.recommended_v_entry
        a_brk = model.recommended_a_brk
        v_cruise = min(cfg.cruise_speed, cfg.vx_max)
        r_latch_nom = max(model.d_stop(v_entry), 0.03)
        s_rem = max(dist - r_latch_nom, 0.0)

        if is_final:
            v_des = min(v_cruise, math.sqrt(v_entry ** 2 + 2.0 * a_brk * s_rem))
        else:
            v_des = max(v_entry, min(v_cruise, cfg.k_cruise_xy * max(dist, 0.20)))

        v_des_w = np.zeros(2, dtype=np.float64)
        if self._obstacles:
            v_des_w = self._compute_world_desired_vel(pos, target_xy)
            v_des_norm = float(np.linalg.norm(v_des_w))
            desired_heading = (
                math.atan2(v_des_w[1], v_des_w[0]) if v_des_norm > 1e-6 else target.yaw
            )
        else:
            assert self._seg_start_xy is not None
            seg_vec = target_xy - self._seg_start_xy
            seg_len = float(np.linalg.norm(seg_vec))
            direct_heading = (
                math.atan2(err_w[1], err_w[0]) if dist > 1e-6 else target.yaw
            )
            if seg_len > 1e-4 and s_rem >= 0.25:
                bearing = math.atan2(seg_vec[1], seg_vec[0])
                e_ct = math.cos(bearing) * (
                    pos[1] - float(self._seg_start_xy[1])
                ) - math.sin(bearing) * (pos[0] - float(self._seg_start_xy[0]))
                delta = -math.atan2(1.5 * e_ct, max(v_des, 0.22))
                delta = max(-0.5, min(0.5, delta))
                desired_heading = wrap_to_pi(bearing + delta)
            else:
                desired_heading = direct_heading

        heading_err = wrap_to_pi(desired_heading - yaw_rad)
        turn_stop_rad_model = 0.10

        if dist >= cfg.dock_radius:
            if self._in_turn:
                if abs(heading_err) < turn_stop_rad_model:
                    self._in_turn = False
            elif abs(heading_err) > cfg.turn_start_rad:
                self._in_turn = True
        else:
            self._in_turn = False

        if self._in_turn:
            self._state = PlannerState.TURN_TO_PATH
            u_w = model.inverse_wz(
                cfg.k_yaw * heading_err,
                walking=False,
                deadband=1e-3,
                wz_max=cfg.wz_max,
            )
            raw_cmd = np.array([0.0, 0.0, u_w], dtype=np.float64)
        else:
            self._state = PlannerState.CRUISE_FOLLOW
            c = math.cos(yaw_rad)
            s = math.sin(yaw_rad)
            heading_scale = max(cfg.min_heading_scale, math.cos(heading_err))
            if self._obstacles:
                vx_b = c * v_des_w[0] + s * v_des_w[1]
                vy_b = -s * v_des_w[0] + c * v_des_w[1]
                vx_des = min(vx_b * heading_scale, v_des) if vx_b >= 0.0 else vx_b
                vy_des = vy_b
            else:
                vx_des = v_des * heading_scale
                vy_des = 0.0

            u_x = model.inverse_vx(vx_des, vx_max=cfg.vx_max, vx_min=cfg.vx_min)
            u_y = model.inverse_vy(
                vy_des,
                vx_des=max(vx_des, 0.0),
                walking=True,
                vy_max=cfg.vy_max,
            )
            u_w = model.inverse_wz(
                cfg.k_yaw * heading_err, walking=True, wz_max=cfg.wz_max
            )
            raw_cmd = np.array([u_x, u_y, u_w], dtype=np.float64)

        cmd = self._apply_limits_model(raw_cmd, dt)
        return self._finish_model_cmd(cmd, dt, has_meas), self._state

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
        v_sim = float(sim_planner._v_est)
        r_sim = float(sim_planner._r_est)

        poses = np.zeros((num_steps, 3), dtype=np.float64)
        for i in range(num_steps):
            poses[i, 0] = x
            poses[i, 1] = y
            poses[i, 2] = theta
            if sim_planner.kinematic_model is not None:
                cmd, state = sim_planner.compute_cmd_vel(
                    [x, y],
                    theta,
                    step_dt_safe,
                    odom_age_s=0.0,
                    measured_vel_b=[v_sim, 0.0, r_sim],
                )
            else:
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
            if sim_planner.kinematic_model is not None:
                model = sim_planner.kinematic_model
                v_sim, r_sim = model.step_zoh(
                    v_sim, r_sim, float(cmd[0]), float(cmd[2]), step_dt_safe
                )
                walking = abs(float(cmd[0])) >= min(
                    model.u_on_plus, model.u_on_minus
                )
                vy_sim = model.vy_ss(float(cmd[1]), walking=walking)
                x += (v_sim * c - vy_sim * s) * step_dt_safe
                y += (v_sim * s + vy_sim * c) * step_dt_safe
                theta = wrap_to_pi(theta + r_sim * step_dt_safe)
            else:
                x += (cmd[0] * c - cmd[1] * s) * step_dt_safe
                y += (cmd[0] * s + cmd[1] * c) * step_dt_safe
                theta = wrap_to_pi(theta + cmd[2] * step_dt_safe)

        return poses
