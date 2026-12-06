"""15-state Bloesch-style Contact-Aided Legged-Inertial EKF (pure Python + NumPy)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import (
    SOLE_OFFSET_LOCAL,
    leg_fk,
    leg_sole_jacobian,
    quat_wxyz_to_rotmat,
    quat_wxyz_to_rpy,
)

_IDX_P = slice(0, 3)
_IDX_V = slice(3, 6)
_IDX_BA = slice(6, 9)
_IDX_FL = slice(9, 12)
_IDX_FR = slice(12, 15)
_FOOT_SLICES = (_IDX_FL, _IDX_FR)
_SIDES = ("left", "right")


@dataclass
class EKFConfig:
    """Configuration parameters for LeggedInertialEKF."""

    gravity: float = 9.81
    dt_min: float = 0.001
    dt_max: float = 0.1
    acc_bias_limit: float = 0.8

    assume_flat_floor: bool = True
    stance_thresh: float = 0.45
    floor_z_thresh: float = 0.6

    # Contact estimator parameters
    contact_h_scale: float = 0.012
    contact_v_scale: float = 0.35
    contact_tau_ref: float = 15.0
    contact_tau_weight: float = 0.25
    contact_ema_alpha: float = 0.65
    contact_prob_min: float = 0.01

    # Continuous-time process noise densities
    sigma_pos_rw: float = 0.002
    sigma_vel_rw: float = 0.12
    sigma_acc_bias_rw: float = 0.005
    sigma_foot_stance_rw: float = 0.001

    # Initial and contact-transition uncertainties
    init_pos_std: float = 0.01
    init_vel_std: float = 0.05
    init_acc_bias_std: float = 0.25
    init_foot_std: float = 0.02
    swing_var: float = 1.0
    anchor_var: float = 0.0004

    # Measurement noise standard deviations
    sigma_fk_pos: float = 0.015
    sigma_fk_vel: float = 0.03
    sigma_floor_z: float = 0.015

    # Mahalanobis squared-distance outlier gates (None or <= 0 disables gating)
    mahalanobis_gate_pos: float | None = 25.0
    mahalanobis_gate_vel: float | None = 25.0
    mahalanobis_gate_floor: float | None = 25.0

    sole_offset: tuple[float, float, float] = (
        float(SOLE_OFFSET_LOCAL[0]),
        float(SOLE_OFFSET_LOCAL[1]),
        float(SOLE_OFFSET_LOCAL[2]),
    )


class LeggedInertialEKF:
    """15-state contact-aided EKF: [p_w(3), v_w(3), b_a(3), p_fL(3), p_fR(3)]."""

    def __init__(self, config: EKFConfig | None = None) -> None:
        self.cfg = config if config is not None else EKFConfig()
        self._sole_offset = np.asarray(self.cfg.sole_offset, dtype=np.float64)
        self._x = np.zeros(15, dtype=np.float64)
        self._P = np.eye(15, dtype=np.float64)
        self._quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._contact_probs = np.array([1.0, 1.0], dtype=np.float64)
        self._prev_stance = np.array([True, True], dtype=bool)
        self._feet_initialized = False
        self._auto_init_z = bool(self.cfg.assume_flat_floor)
        self.reset()

    def reset(
        self,
        pos_w: np.ndarray | list[float] | None = None,
        yaw: float | None = None,
        quat_wxyz: np.ndarray | list[float] | None = None,
        q_urdf: np.ndarray | list[float] | None = None,
    ) -> None:
        """Reset filter state, covariance, and foot anchors."""
        self._x = np.zeros(15, dtype=np.float64)

        diag_var = np.empty(15, dtype=np.float64)
        diag_var[_IDX_P] = self.cfg.init_pos_std ** 2
        diag_var[_IDX_V] = self.cfg.init_vel_std ** 2
        diag_var[_IDX_BA] = self.cfg.init_acc_bias_std ** 2
        diag_var[_IDX_FL] = self.cfg.init_foot_std ** 2
        diag_var[_IDX_FR] = self.cfg.init_foot_std ** 2
        self._P = np.diag(diag_var)

        if quat_wxyz is not None:
            q = np.asarray(quat_wxyz, dtype=np.float64)
            norm = float(np.linalg.norm(q))
            self._quat_wxyz = q / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])
        elif yaw is not None:
            half = 0.5 * float(yaw)
            self._quat_wxyz = np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)
        else:
            self._quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self._contact_probs = np.array([1.0, 1.0], dtype=np.float64)
        self._prev_stance = np.array([True, True], dtype=bool)

        if pos_w is not None:
            self._x[_IDX_P] = np.asarray(pos_w, dtype=np.float64)
            self._auto_init_z = False
        else:
            self._auto_init_z = bool(self.cfg.assume_flat_floor)

        if q_urdf is not None:
            q_arr = np.asarray(q_urdf, dtype=np.float64)
            R_wb = quat_wxyz_to_rotmat(self._quat_wxyz)
            p_sole_l, _, _ = leg_fk(q_arr[0:6], "left", self._sole_offset)
            p_sole_r, _, _ = leg_fk(q_arr[6:12], "right", self._sole_offset)
            if self._auto_init_z:
                z_l = float((R_wb @ p_sole_l)[2])
                z_r = float((R_wb @ p_sole_r)[2])
                self._x[2] = -min(z_l, z_r)
                self._auto_init_z = False

            self._x[_IDX_FL] = self._x[_IDX_P] + R_wb @ p_sole_l
            self._x[_IDX_FR] = self._x[_IDX_P] + R_wb @ p_sole_r
            for fi in _FOOT_SLICES:
                self._P[:, fi] = self._P[:, _IDX_P]
                self._P[fi, :] = self._P[_IDX_P, :]
                self._P[fi, fi] = self._P[_IDX_P, _IDX_P] + (self.cfg.init_foot_std ** 2) * np.eye(3)
            self._P = 0.5 * (self._P + self._P.T)
            self._feet_initialized = True
        else:
            self._feet_initialized = False

    def predict(
        self,
        lin_acc_b: np.ndarray,
        ang_vel_b: np.ndarray,  # kept in signature for IMU API parity
        quat_wxyz: np.ndarray,
        dt: float,
    ) -> bool:
        """Propagate state and covariance forward using IMU specific force."""
        del ang_vel_b
        q = np.asarray(quat_wxyz, dtype=np.float64)
        norm = float(np.linalg.norm(q))
        if norm > 1e-12:
            self._quat_wxyz = q / norm

        if not (self.cfg.dt_min <= dt <= self.cfg.dt_max):
            return False

        R_wb = quat_wxyz_to_rotmat(self._quat_wxyz)
        acc_b = np.asarray(lin_acc_b, dtype=np.float64)
        g_w = np.array([0.0, 0.0, self.cfg.gravity], dtype=np.float64)
        a_w = R_wb @ (acc_b - self._x[_IDX_BA]) - g_w

        self._x[_IDX_P] = self._x[_IDX_P] + self._x[_IDX_V] * dt + 0.5 * a_w * (dt * dt)
        self._x[_IDX_V] = self._x[_IDX_V] + a_w * dt
        self._x[_IDX_BA] = np.clip(
            self._x[_IDX_BA], -self.cfg.acc_bias_limit, self.cfg.acc_bias_limit
        )

        F = np.eye(15, dtype=np.float64)
        F[_IDX_P, _IDX_V] = np.eye(3, dtype=np.float64) * dt
        F[_IDX_P, _IDX_BA] = -0.5 * R_wb * (dt * dt)
        F[_IDX_V, _IDX_BA] = -R_wb * dt

        Q = np.zeros((15, 15), dtype=np.float64)
        sv2 = self.cfg.sigma_vel_rw ** 2
        sp2 = self.cfg.sigma_pos_rw ** 2
        Q[_IDX_P, _IDX_P] = (sp2 * dt + sv2 * (dt ** 3) / 3.0) * np.eye(3)
        Q[_IDX_V, _IDX_V] = (sv2 * dt) * np.eye(3)
        Q_pv = (0.5 * sv2 * (dt * dt)) * np.eye(3)
        Q[_IDX_P, _IDX_V] = Q_pv
        Q[_IDX_V, _IDX_P] = Q_pv
        Q[_IDX_BA, _IDX_BA] = ((self.cfg.sigma_acc_bias_rw ** 2) * dt) * np.eye(3)

        q_foot = (self.cfg.sigma_foot_stance_rw ** 2) * dt
        Q[_IDX_FL, _IDX_FL] = q_foot * np.eye(3)
        Q[_IDX_FR, _IDX_FR] = q_foot * np.eye(3)

        self._P = F @ self._P @ F.T + Q
        self._P = 0.5 * (self._P + self._P.T)
        return True

    def estimate_contact_probs(
        self,
        R_wb: np.ndarray,
        q_urdf: np.ndarray,
        dq_urdf: np.ndarray,
        ang_vel_b: np.ndarray,
        tau_urdf: np.ndarray | None = None,
    ) -> np.ndarray:
        """Estimate smooth [left, right] stance contact probabilities in [contact_prob_min, 1.0]."""
        q_arr = np.asarray(q_urdf, dtype=np.float64)
        dq_arr = np.asarray(dq_urdf, dtype=np.float64)
        omega_b = np.asarray(ang_vel_b, dtype=np.float64)

        p_soles = []
        z_world = []
        speeds = []
        for idx, side in enumerate(_SIDES):
            sl = slice(6 * idx, 6 * (idx + 1))
            p_sole, _, _ = leg_fk(q_arr[sl], side, self._sole_offset)
            J_sole = leg_sole_jacobian(q_arr[sl], side, self._sole_offset)
            v_sole_rot = J_sole @ dq_arr[sl] + np.cross(omega_b, p_sole)
            p_soles.append(p_sole)
            z_world.append(float((R_wb @ p_sole)[2]))
            speeds.append(float(np.linalg.norm(v_sole_rot)))

        z_min = min(z_world)
        h_scale = max(self.cfg.contact_h_scale, 1e-4)
        v_scale = max(self.cfg.contact_v_scale, 1e-4)

        raw = np.empty(2, dtype=np.float64)
        for idx in range(2):
            dz = max(0.0, z_world[idx] - z_min)
            s_height = np.exp(-((dz / h_scale) ** 2))
            lift_weight = 1.0 - s_height
            s_vel = np.exp(-lift_weight * ((speeds[idx] / v_scale) ** 2))
            raw[idx] = s_height * s_vel

        if tau_urdf is not None:
            tau_arr = np.asarray(tau_urdf, dtype=np.float64)
            if tau_arr.shape[0] >= 12 and np.any(np.abs(tau_arr[:12]) > 1e-6):
                # Knee (local idx 3) and ankle pitch (local idx 4) support loads
                loads = np.array(
                    [
                        abs(tau_arr[3]) + 0.5 * abs(tau_arr[4]),
                        abs(tau_arr[9]) + 0.5 * abs(tau_arr[10]),
                    ],
                    dtype=np.float64,
                )
                max_load = float(np.max(loads))
                if max_load > 0.1:
                    norm_ref = max(max_load, 2.0)
                    s_tau = np.clip(loads / norm_ref, 0.05, 1.0)
                    w = float(np.clip(self.cfg.contact_tau_weight, 0.0, 1.0))
                    raw = (1.0 - w) * raw + w * (raw * s_tau + 0.25 * s_tau * (1.0 - raw))

        alpha = float(np.clip(self.cfg.contact_ema_alpha, 0.0, 1.0))
        smoothed = alpha * raw + (1.0 - alpha) * self._contact_probs
        self._contact_probs = np.clip(smoothed, self.cfg.contact_prob_min, 1.0)
        return self._contact_probs.copy()

    def _apply_measurement(
        self,
        H: np.ndarray,
        residual: np.ndarray,
        R_cov: np.ndarray,
        mahalanobis_gate: float | None,
    ) -> None:
        """Apply a Joseph-form EKF measurement update with optional Mahalanobis gating."""
        HP = H @ self._P
        S = HP @ H.T + R_cov
        if mahalanobis_gate is not None and mahalanobis_gate > 0.0:
            try:
                d2 = float(residual.T @ np.linalg.solve(S, residual))
            except np.linalg.LinAlgError:
                return
            if not np.isfinite(d2) or d2 > mahalanobis_gate:
                return

        try:
            K = np.linalg.solve(S, HP).T
        except np.linalg.LinAlgError:
            return

        self._x = self._x + K @ residual
        self._x[_IDX_BA] = np.clip(
            self._x[_IDX_BA], -self.cfg.acc_bias_limit, self.cfg.acc_bias_limit
        )
        I_KH = np.eye(15, dtype=np.float64) - K @ H
        self._P = I_KH @ self._P @ I_KH.T + K @ R_cov @ K.T
        self._P = 0.5 * (self._P + self._P.T)

    def update_kinematics(
        self,
        quat_wxyz: np.ndarray,
        ang_vel_b: np.ndarray,
        q_urdf: np.ndarray,
        dq_urdf: np.ndarray,
        tau_urdf: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update contact states and fuse leg FK position, velocity, and flat-floor constraints."""
        q = np.asarray(quat_wxyz, dtype=np.float64)
        norm = float(np.linalg.norm(q))
        if norm > 1e-12:
            self._quat_wxyz = q / norm

        R_wb = quat_wxyz_to_rotmat(self._quat_wxyz)
        R_bw = R_wb.T
        q_arr = np.asarray(q_urdf, dtype=np.float64)
        dq_arr = np.asarray(dq_urdf, dtype=np.float64)
        omega_b = np.asarray(ang_vel_b, dtype=np.float64)

        p_soles = []
        J_soles = []
        for idx, side in enumerate(_SIDES):
            sl = slice(6 * idx, 6 * (idx + 1))
            p_sole, _, _ = leg_fk(q_arr[sl], side, self._sole_offset)
            J_sole = leg_sole_jacobian(q_arr[sl], side, self._sole_offset)
            p_soles.append(p_sole)
            J_soles.append(J_sole)

        probs = self.estimate_contact_probs(R_wb, q_arr, dq_arr, omega_b, tau_urdf=tau_urdf)

        if not self._feet_initialized:
            if self._auto_init_z:
                z_l = float((R_wb @ p_soles[0])[2])
                z_r = float((R_wb @ p_soles[1])[2])
                self._x[2] += -min(z_l, z_r)
                self._auto_init_z = False
            for idx, fi in enumerate(_FOOT_SLICES):
                self._x[fi] = self._x[_IDX_P] + R_wb @ p_soles[idx]
                self._P[:, fi] = self._P[:, _IDX_P]
                self._P[fi, :] = self._P[_IDX_P, :]
                self._P[fi, fi] = self._P[_IDX_P, _IDX_P] + (self.cfg.init_foot_std ** 2) * np.eye(3)
                self._prev_stance[idx] = bool(probs[idx] >= self.cfg.stance_thresh)
            self._P = 0.5 * (self._P + self._P.T)
            self._feet_initialized = True

        I3 = np.eye(3, dtype=np.float64)

        for idx, fi in enumerate(_FOOT_SLICES):
            c_i = float(probs[idx])
            p_sole_i = p_soles[idx]
            J_i = J_soles[idx]

            if c_i < self.cfg.stance_thresh:
                # Swing foot: track FK relative to base and release correlation
                self._x[fi] = self._x[_IDX_P] + R_wb @ p_sole_i
                self._P[:, fi] = 0.0
                self._P[fi, :] = 0.0
                self._P[fi, fi] = self.cfg.swing_var * I3
                self._prev_stance[idx] = False
                continue

            if not self._prev_stance[idx]:
                # Touchdown: anchor world foot position and correlate with base position
                self._x[fi] = self._x[_IDX_P] + R_wb @ p_sole_i
                self._P[:, fi] = self._P[:, _IDX_P]
                self._P[fi, :] = self._P[_IDX_P, :]
                self._P[fi, fi] = self._P[_IDX_P, _IDX_P] + self.cfg.anchor_var * I3
                self._P = 0.5 * (self._P + self._P.T)
                self._prev_stance[idx] = True

            # (a) FK relative foot position update: h(x) = R_wb^T (p_fi - p_w)
            H_pos = np.zeros((3, 15), dtype=np.float64)
            H_pos[:, _IDX_P] = -R_bw
            H_pos[:, fi] = R_bw
            h_pos = R_bw @ (self._x[fi] - self._x[_IDX_P])
            R_pos = ((self.cfg.sigma_fk_pos ** 2) / c_i) * I3
            self._apply_measurement(
                H_pos, p_sole_i - h_pos, R_pos, self.cfg.mahalanobis_gate_pos
            )

            # (b) FK stance foot velocity consistency: h(x) = R_wb^T v_w
            z_vel = -(J_i @ dq_arr[6 * idx : 6 * (idx + 1)] + np.cross(omega_b, p_sole_i))
            H_vel = np.zeros((3, 15), dtype=np.float64)
            H_vel[:, _IDX_V] = R_bw
            h_vel = R_bw @ self._x[_IDX_V]
            R_vel = ((self.cfg.sigma_fk_vel ** 2) / c_i) * I3
            self._apply_measurement(
                H_vel, z_vel - h_vel, R_vel, self.cfg.mahalanobis_gate_vel
            )

            # (c) Soft flat-floor Z height constraint
            if self.cfg.assume_flat_floor and c_i >= self.cfg.floor_z_thresh:
                H_floor = np.zeros((1, 15), dtype=np.float64)
                H_floor[0, fi.start + 2] = 1.0
                r_floor = np.array([0.0 - self._x[fi.start + 2]], dtype=np.float64)
                R_floor = np.array([[(self.cfg.sigma_floor_z ** 2) / c_i]], dtype=np.float64)
                self._apply_measurement(
                    H_floor, r_floor, R_floor, self.cfg.mahalanobis_gate_floor
                )

        return probs

    def step(
        self,
        lin_acc_b: np.ndarray,
        ang_vel_b: np.ndarray,
        quat_wxyz: np.ndarray,
        q_urdf: np.ndarray,
        dq_urdf: np.ndarray,
        dt: float,
        tau_urdf: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Run one prediction + kinematic update cycle and return the current state."""
        self.predict(lin_acc_b, ang_vel_b, quat_wxyz, dt)
        self.update_kinematics(quat_wxyz, ang_vel_b, q_urdf, dq_urdf, tau_urdf=tau_urdf)
        return self.get_state()

    def get_state(self) -> dict[str, np.ndarray | float]:
        """Return a snapshot of the estimated base and foot states."""
        R_wb = quat_wxyz_to_rotmat(self._quat_wxyz)
        rpy = quat_wxyz_to_rpy(self._quat_wxyz)
        vel_w = self._x[_IDX_V].copy()
        vel_b = R_wb.T @ vel_w
        return {
            "pos_w": self._x[_IDX_P].copy(),
            "vel_w": vel_w,
            "vel_b": vel_b,
            "quat_wxyz": self._quat_wxyz.copy(),
            "rpy": rpy,
            "yaw": float(rpy[2]),
            "acc_bias": self._x[_IDX_BA].copy(),
            "contact_probs": self._contact_probs.copy(),
            "foot_pos_w": np.vstack([self._x[_IDX_FL], self._x[_IDX_FR]]),
        }

    @property
    def state(self) -> np.ndarray:
        return self._x.copy()

    @property
    def covariance(self) -> np.ndarray:
        return self._P.copy()
