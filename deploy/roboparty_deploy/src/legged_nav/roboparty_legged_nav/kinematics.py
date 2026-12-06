"""Pure-NumPy forward kinematics and analytical sole Jacobian for RPO v2 legs."""

from __future__ import annotations

import numpy as np

SOLE_OFFSET_LOCAL = np.array([0.0, 0.0, -0.0451], dtype=np.float64)

# Joint chain definitions extracted directly from description/rpo_description/urdf/rpo.urdf.
# All joint rpy values in the URDF are (0, 0, 0). Oblique axes are normalized to unit length
# to match MuJoCo / Pinocchio kinematics exactly.
_LEFT_ORIGINS = np.array(
    [
        [-0.071093, 0.0725, -0.051778],
        [-0.017693, 0.0, -0.072346],
        [0.060622, 0.02085, -0.035],
        [0.0, 0.0, -0.25],
        [0.0, -0.02085, -0.3],
        [0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

_LEFT_AXES_RAW = np.array(
    [
        [-0.5, 0.0, -0.86603],
        [0.86603, 0.0, -0.5],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

_RIGHT_ORIGINS = np.array(
    [
        [-0.071093, -0.0725, -0.051778],
        [-0.0189924084475403, 0.0, -0.0715958163677252],
        [0.0619208163652291, -0.0208499999999942, -0.0357500000093095],
        [0.0, 0.0, -0.250000000000016],
        [0.0, 0.0208500000000073, -0.299999999999986],
        [0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

_RIGHT_AXES_RAW = np.array(
    [
        [-0.5, 0.0, -0.86603],
        [0.86603, 0.0, -0.5],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


_LEFT_AXES = _normalize_rows(_LEFT_AXES_RAW)
_RIGHT_AXES = _normalize_rows(_RIGHT_AXES_RAW)

_LEG_CHAINS = {
    "left": (_LEFT_ORIGINS, _LEFT_AXES),
    "l": (_LEFT_ORIGINS, _LEFT_AXES),
    "right": (_RIGHT_ORIGINS, _RIGHT_AXES),
    "r": (_RIGHT_ORIGINS, _RIGHT_AXES),
}


def _get_leg_chain(side: str) -> tuple[np.ndarray, np.ndarray]:
    key = side.strip().lower()
    if key not in _LEG_CHAINS:
        raise ValueError(f"Invalid leg side '{side}'; expected 'left' or 'right'.")
    return _LEG_CHAINS[key]


def skew(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric matrix [v]_x for cross product v x u."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def axis_angle_to_rotmat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Convert an axis-angle rotation into a 3x3 rotation matrix via Rodrigues' formula."""
    axis_arr = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis_arr))
    if norm < 1e-12 or abs(angle) < 1e-15:
        return np.eye(3, dtype=np.float64)
    u = axis_arr / norm
    K = skew(u)
    s = np.sin(angle)
    c = np.cos(angle)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a [w, x, y, z] quaternion to a 3x3 rotation matrix R_wb."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit [w, x, y, z] quaternion (w >= 0)."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    if q[0] < 0.0:
        q = -q
    return q


def quat_wxyz_to_rpy(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a [w, x, y, z] quaternion to intrinsic ZYX (roll, pitch, yaw) radians."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    w, x, y, z = q / norm

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw], dtype=np.float64)


def wrap_to_pi(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians into [-pi, pi)."""
    wrapped = (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi
    if np.ndim(angle) == 0:
        return float(wrapped)
    return wrapped


def leg_fk(
    q_leg: np.ndarray,
    side: str,
    sole_offset: np.ndarray = SOLE_OFFSET_LOCAL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute base-frame sole position, ankle position, and ankle orientation.

    Args:
        q_leg: 6-element joint angle array [yaw, roll, pitch, knee, ankle_pitch, ankle_roll].
        side: 'left' or 'right'.
        sole_offset: Sole offset vector in the ankle_roll_link frame.

    Returns:
        (p_sole_b, p_ankle_b, R_ankle_b) all expressed in base_link frame.
    """
    q = np.asarray(q_leg, dtype=np.float64)
    if q.shape[0] < 6:
        raise ValueError(f"Expected at least 6 leg joints, got {q.shape[0]}.")
    origins, axes = _get_leg_chain(side)
    sole = np.asarray(sole_offset, dtype=np.float64)

    p = np.zeros(3, dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    for i in range(6):
        p = p + R @ origins[i]
        R = R @ axis_angle_to_rotmat(axes[i], float(q[i]))

    p_ankle_b = p
    R_ankle_b = R
    p_sole_b = p_ankle_b + R_ankle_b @ sole
    return p_sole_b, p_ankle_b, R_ankle_b


def leg_sole_jacobian(
    q_leg: np.ndarray,
    side: str,
    sole_offset: np.ndarray = SOLE_OFFSET_LOCAL,
) -> np.ndarray:
    """Compute the 3x6 geometric linear velocity Jacobian of the sole in base_link frame."""
    q = np.asarray(q_leg, dtype=np.float64)
    if q.shape[0] < 6:
        raise ValueError(f"Expected at least 6 leg joints, got {q.shape[0]}.")
    origins, axes = _get_leg_chain(side)
    sole = np.asarray(sole_offset, dtype=np.float64)

    p = np.zeros(3, dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    joint_positions = np.empty((6, 3), dtype=np.float64)
    joint_axes_b = np.empty((6, 3), dtype=np.float64)

    for i in range(6):
        p = p + R @ origins[i]
        joint_positions[i] = p
        joint_axes_b[i] = R @ axes[i]
        R = R @ axis_angle_to_rotmat(axes[i], float(q[i]))

    p_sole_b = p + R @ sole
    J = np.empty((3, 6), dtype=np.float64)
    for i in range(6):
        J[:, i] = np.cross(joint_axes_b[i], p_sole_b - joint_positions[i])
    return J
