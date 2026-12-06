"""MuJoCo 250 Hz FP64 + ONNX 50 Hz Plant wrapper for RPO v2 SE(2) identification."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
import yaml


def _find_repo_root(start: Path) -> Path:
    """Locate repository root containing both description/ and deploy/."""
    for parent in (start, *start.parents):
        if (parent / "description").is_dir() and (parent / "deploy").is_dir():
            return parent
    return start.parents[2]


def _quat_wxyz_to_gravity_b(quat_wxyz: np.ndarray) -> np.ndarray:
    """Exact match to InferenceNode::get_gravity_b_obs: q_b2w.inverse() * [0, 0, -1]."""
    w, x, y, z = quat_wxyz
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return np.array([gx, gy, gz], dtype=np.float32)


def _update_stacked_obs_frame_major(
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


class PlantRPO:
    """RPO v2 MuJoCo + ONNX velocity-tracking plant compatible with se2_v24."""

    def __init__(self, cfg_path: str | Path | None = None, seed: int = 0) -> None:
        here = Path(__file__).resolve()
        self.repo_root = _find_repo_root(here.parent)
        default_cfg = here.parent / "config" / "plant_rpo.yaml"
        cfg_file = Path(cfg_path).resolve() if cfg_path is not None else default_cfg
        self.cfg: dict[str, Any] = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        cfg_base = cfg_file.parent

        def _resolve(rel_or_abs: str | Path) -> Path:
            p = Path(str(rel_or_abs)).expanduser()
            if p.is_absolute():
                return p
            cand_cfg = (cfg_base / p).resolve()
            if cand_cfg.exists():
                return cand_cfg
            return (self.repo_root / p).resolve()

        self.seed = int(seed)
        m_cfg = self.cfg["model"]
        p_cfg = self.cfg["policy"]
        a_cfg = self.cfg["actuators"]

        self.dt_sim = float(m_cfg.get("timestep", 0.004))
        self.dec = int(m_cfg.get("decimation", 5))
        self.dt = self.dt_sim * self.dec
        self.settle_s = float(m_cfg.get("settle_s", 1.5))

        self.base_pos0 = np.asarray(m_cfg.get("base_init_pos", [0.0, 0.0, 0.747]), dtype=np.float64)
        self.base_quat0 = np.asarray(m_cfg.get("base_init_quat", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)

        self.obs_num = int(p_cfg.get("obs_num", 78))
        self.num_actions = int(p_cfg.get("num_actions", 23))
        self.frame_stack = int(p_cfg.get("frame_stack", 10))
        self.action_scale = float(p_cfg.get("action_scale", 0.25))
        clip_cmd = np.asarray(p_cfg.get("clip_cmd", [-0.4, 0.6, -0.4, 0.4, -0.8, 0.8]), dtype=np.float64)
        self.cmd_lower = np.array([clip_cmd[0], clip_cmd[2], clip_cmd[4]], dtype=np.float64)
        self.cmd_upper = np.array([clip_cmd[1], clip_cmd[3], clip_cmd[5]], dtype=np.float64)
        self.usd2urdf = np.asarray(p_cfg["usd2urdf"], dtype=np.int64)

        self.q_default_urdf = np.asarray(a_cfg["joint_default_angle"], dtype=np.float32)
        self.kp_urdf = np.asarray(a_cfg["kp"], dtype=np.float64)
        self.kd_urdf = np.asarray(a_cfg["kd"], dtype=np.float64)
        self.effort_urdf = np.asarray(a_cfg["effort"], dtype=np.float64)
        self.armature = float(a_cfg.get("armature", 0.01))

        urdf_path = _resolve(m_cfg["urdf"])
        onnx_path = _resolve(m_cfg["policy"])

        self.model = self._build_model(urdf_path, m_cfg)
        self.data = mujoco.MjData(self.model)

        self.base_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, str(m_cfg.get("base_body", "base_link"))
        )
        self.gyr_adr = int(self.model.sensor("imu_ang_vel").adr[0])
        self.floor_id = self._find_floor()

        self.foot_geoms: dict[str, set[int]] = {}
        for side, key, default_name in (
            ("left", "left_foot", "left_ankle_roll_link"),
            ("right", "right_foot", "right_ankle_roll_link"),
        ):
            body_name = str(m_cfg.get(key, default_name))
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                raise ValueError(f"Foot body not found in MuJoCo model: {body_name}")
            geoms = {
                g
                for g in range(self.model.ngeom)
                if self.model.geom_bodyid[g] == bid
                and (self.model.geom_contype[g] != 0 or self.model.geom_conaffinity[g] != 0)
            }
            if not geoms:
                geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == bid}
            self.foot_geoms[side] = geoms

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.in_name = self.sess.get_inputs()[0].name
        expected_dim = self.sess.get_inputs()[0].shape[1]
        if expected_dim != self.obs_num * self.frame_stack:
            raise ValueError(
                f"ONNX input dim mismatch: expected {self.obs_num * self.frame_stack}, got {expected_dim}"
            )

        self._input_buffer = np.zeros(expected_dim, dtype=np.float32)
        self._output_buffer = np.zeros(self.num_actions, dtype=np.float32)
        self._is_first_frame = True
        self._gyr_avg = np.zeros(3, dtype=np.float64)
        self._step_idx = 0
        self.t = 0.0

        self.reset()

    def _build_model(self, urdf_path: Path, m_cfg: dict[str, Any]) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(str(urdf_path))
        spec.compiler.fusestatic = False
        spec.compiler.discardvisual = False

        base = spec.body(str(m_cfg.get("base_body", "base_link")))
        base.add_freejoint(name="floating_base_joint")
        base.add_site(name="imu", pos=[0.0, 0.0, 0.0], size=[0.01, 0.0, 0.0])

        spec.add_sensor(
            name="imu_ang_vel",
            type=mujoco.mjtSensor.mjSENS_GYRO,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname="imu",
        )
        spec.add_sensor(
            name="imu_lin_vel",
            type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname="imu",
        )
        spec.add_sensor(
            name="imu_acc",
            type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname="imu",
        )

        robot_friction = list(m_cfg.get("robot_friction", [0.8, 0.005, 0.0001]))
        for body in spec.bodies:
            for i, geom in enumerate(body.geoms):
                collision = geom.contype != 0 or geom.conaffinity != 0
                geom.name = f"{body.name}_{'collision' if collision else 'visual'}_{i}"
                geom.group = 3 if collision else 2
                if collision:
                    geom.friction = robot_friction
                    geom.condim = 3

        floor_friction = list(m_cfg.get("floor_friction", [0.85, 0.005, 0.0001]))
        spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[0.0, 0.0, 0.05],
            friction=floor_friction,
            rgba=[0.18, 0.22, 0.28, 1.0],
        )

        joint_names = [j.name for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
        if len(joint_names) != self.num_actions:
            raise ValueError(f"Expected {self.num_actions} joints, found {len(joint_names)}")

        for idx, jname in enumerate(joint_names):
            j = spec.joint(jname)
            j.armature = self.armature
            act = spec.add_actuator(
                name=f"act_{jname}",
                target=jname,
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
            )
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = self.kp_urdf[idx]
            act.biasprm[1] = -self.kp_urdf[idx]
            act.biasprm[2] = -self.kd_urdf[idx]
            act.forcelimited = True
            act.forcerange[:] = [-self.effort_urdf[idx], self.effort_urdf[idx]]

        spec.option.timestep = self.dt_sim
        return spec.compile()

    def _find_floor(self) -> int:
        planes = [i for i in range(self.model.ngeom) if self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE]
        named = [
            i
            for i in planes
            if (self.model.geom(i).name or "") in ("floor", "ground")
            or "floor" in (self.model.geom(i).name or "")
            or "ground" in (self.model.geom(i).name or "")
        ]
        return (named or planes or [-1])[0]

    def _contact(self, side: str) -> float:
        if self.floor_id < 0:
            return 0.0
        geoms = self.foot_geoms[side]
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == self.floor_id and c.geom2 in geoms) or (
                c.geom2 == self.floor_id and c.geom1 in geoms
            ):
                return 1.0
        return 0.0

    def _step_internal(self, cmd_clipped: np.ndarray) -> None:
        d = self.data
        q_urdf = d.qpos[7:].astype(np.float64)
        dq_urdf = d.qvel[6:].astype(np.float64)
        quat_wxyz = d.qpos[3:7].astype(np.float64)
        grav_b = _quat_wxyz_to_gravity_b(quat_wxyz.astype(np.float32))

        dof_pos_usd = (q_urdf[self.usd2urdf] - self.q_default_urdf[self.usd2urdf]).astype(np.float32)
        dof_vel_usd = dq_urdf[self.usd2urdf].astype(np.float32)
        last_act_usd = self._output_buffer.copy()

        obs_single = np.concatenate(
            [
                self._gyr_avg.astype(np.float32),
                grav_b,
                cmd_clipped.astype(np.float32),
                dof_pos_usd,
                dof_vel_usd,
                last_act_usd,
            ]
        )
        _update_stacked_obs_frame_major(
            self._input_buffer,
            obs_single,
            self.obs_num,
            self.frame_stack,
            self._is_first_frame,
        )
        self._is_first_frame = False

        out = self.sess.run(None, {self.in_name: self._input_buffer[None, :]})[0][0]
        self._output_buffer[:] = out

        act_urdf = np.zeros(self.num_actions, dtype=np.float32)
        act_urdf[self.usd2urdf] = self._output_buffer * self.action_scale + self.q_default_urdf[self.usd2urdf]
        d.ctrl[:] = act_urdf

        gyr_sum = np.zeros(3, dtype=np.float64)
        for _ in range(self.dec):
            mujoco.mj_step(self.model, d)
            gyr_sum += d.sensordata[self.gyr_adr : self.gyr_adr + 3]
        self._gyr_avg = gyr_sum / float(self.dec)

    def reset(self) -> None:
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[0:3] = self.base_pos0
        d.qpos[3:7] = self.base_quat0
        d.qpos[7:] = self.q_default_urdf
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, d)

        self._input_buffer.fill(0.0)
        self._output_buffer.fill(0.0)
        self._is_first_frame = True
        self._gyr_avg.fill(0.0)

        zero_cmd = np.zeros(3, dtype=np.float64)
        settle_steps = int(round(self.settle_s / self.dt))
        for _ in range(settle_steps):
            self._step_internal(zero_cmd)

        self._step_idx = 0
        self.t = 0.0

    def step_control(self, vx: float, vy: float, yaw: float) -> dict[str, float]:
        raw_cmd = np.array([vx, vy, yaw], dtype=np.float64)
        cmd_clipped = np.clip(raw_cmd, self.cmd_lower, self.cmd_upper)

        self._step_internal(cmd_clipped)
        self._step_idx += 1
        self.t = self._step_idx * self.dt

        d = self.data
        rot = d.xmat[self.base_id].reshape(3, 3)
        psi = float(np.arctan2(rot[1, 0], rot[0, 0]))
        c, s = float(np.cos(psi)), float(np.sin(psi))
        vw = d.qvel[0:3]
        gait0 = self._contact("left")
        gait1 = self._contact("right")
        phase_on = 1.0 if (gait0 < 0.5 or gait1 < 0.5 or float(np.linalg.norm(cmd_clipped)) > 1e-6) else 0.0

        return {
            "t": float(self.t),
            "cmd_x": float(cmd_clipped[0]),
            "cmd_y": float(cmd_clipped[1]),
            "cmd_psi": float(cmd_clipped[2]),
            "vx_b": float(c * vw[0] + s * vw[1]),
            "vy_b": float(-s * vw[0] + c * vw[1]),
            "yaw": psi,
            "yaw_rate": float(d.qvel[5]),
            "x": float(d.xpos[self.base_id, 0]),
            "y": float(d.xpos[self.base_id, 1]),
            "base_h": float(d.xpos[self.base_id, 2]),
            "gait0": float(gait0),
            "gait1": float(gait1),
            "phase_on": float(phase_on),
        }
