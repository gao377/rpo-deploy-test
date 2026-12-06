"""RPO SE(2) empirical kinematic model (rpo_se2_kinematic_model_v1) and inverse servos."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "rpo_se2_kinematic_model_v1"


class _DictAccessMixin:
    """Allow both attribute access and dict-like key lookup on parameter blocks."""

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self) -> list[str]:
        return list(asdict(self).keys())  # type: ignore[arg-type]


@dataclass
class GateParams(_DictAccessMixin):
    u_off_plus: float = 0.1762
    u_on_plus: float = 0.1768
    v_on_plus: float = 0.0457
    u_off_minus: float = 0.1194
    u_on_minus: float = 0.1200
    v_on_minus: float = -0.0203
    vy_on_inplace: float = 0.1537
    w_off_inplace: float = 0.2575
    w_on_inplace: float = 0.2588


@dataclass
class ForwardParams(_DictAccessMixin):
    K_plus: float = 1.0337
    K_minus: float = 1.3972
    K_paired: float = 1.1769
    R2_plus: float = 0.9979
    u_plus: list[float] = field(
        default_factory=lambda: [0.1768, 0.187, 0.20, 0.22, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    )
    v_plus: list[float] = field(
        default_factory=lambda: [0.0457, 0.1547, 0.2075, 0.2268, 0.2543, 0.3061, 0.3597, 0.4109, 0.4590, 0.5145, 0.5636, 0.6382]
    )
    u_minus: list[float] = field(
        default_factory=lambda: [0.120, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    )
    v_minus: list[float] = field(
        default_factory=lambda: [0.0203, 0.3344, 0.3345, 0.3926, 0.4288, 0.4320, 0.5007]
    )


@dataclass
class DynamicsParams(_DictAccessMixin):
    tau_v: float = 0.27
    td_v: float = 0.15
    tau_prbs: float = 0.46
    phase_disp_pct: float = 1.60
    gait_hz: float = 1.124


@dataclass
class LateralParams(_DictAccessMixin):
    K_vy_plus: float = 0.8190
    K_vy_minus: float = 0.8495
    K_vy: float = 0.8343
    b_vy: float = -0.00295
    b_vy_std: float = 0.00034


@dataclass
class YawParams(_DictAccessMixin):
    K_omega: float = 1.0392
    K_plus: float = 1.0418
    K_minus: float = 1.0670
    tau_psi: float = 0.03
    drift_r: float = -0.00644
    w_inplace: list[float] = field(
        default_factory=lambda: [0.2588, 0.26, 0.30, 0.40, 0.50, 0.60, 0.70]
    )
    r_inplace: list[float] = field(
        default_factory=lambda: [0.1179, 0.1180, 0.2762, 0.3981, 0.4495, 0.4885, 0.6074]
    )


@dataclass
class TerminalParams(_DictAccessMixin):
    stop_v: list[float] = field(
        default_factory=lambda: [0.0, 0.1570, 0.2176, 0.3224, 0.4008, 0.5189]
    )
    stop_d: list[float] = field(
        default_factory=lambda: [0.015, 0.0995, 0.1124, 0.1340, 0.1823, 0.2279]
    )
    recommended_v_entry: float = 0.20
    recommended_a_brk: float = 0.45


def _interp_sorted_pos(
    x: float, xs: np.ndarray, ys: np.ndarray, extrap_slope: float
) -> float:
    """Piecewise-linear interpolation on ascending positive xs with linear upper extrap."""
    if len(xs) == 0:
        return float(x * extrap_slope)
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1] + extrap_slope * (x - xs[-1]))
    return float(np.interp(x, xs, ys))


class SE2KinematicModel:
    """Empirical SE(2) kinematic + ZOH dynamic model for RPO gait policies."""

    def __init__(
        self,
        gate: GateParams | None = None,
        forward: ForwardParams | None = None,
        dynamics: DynamicsParams | None = None,
        lateral: LateralParams | None = None,
        yaw: YawParams | None = None,
        terminal: TerminalParams | None = None,
        schema: str = SCHEMA_VERSION,
    ) -> None:
        self.schema = str(schema)
        self.gate = gate if gate is not None else GateParams()
        self.forward = forward if forward is not None else ForwardParams()
        self.dynamics = dynamics if dynamics is not None else DynamicsParams()
        self.lateral = lateral if lateral is not None else LateralParams()
        self.yaw = yaw if yaw is not None else YawParams()
        self.terminal = terminal if terminal is not None else TerminalParams()
        self._rebuild_tables()

    def _rebuild_tables(self) -> None:
        # Forward + table sorted ascending by u
        u_p = np.asarray(self.forward.u_plus, dtype=np.float64)
        v_p = np.asarray(self.forward.v_plus, dtype=np.float64)
        if len(u_p) > 0:
            order_u = np.argsort(u_p)
            self._u_plus = u_p[order_u]
            self._v_plus_by_u = v_p[order_u]
            order_v = np.argsort(self._v_plus_by_u)
            self._v_plus_sorted = self._v_plus_by_u[order_v]
            self._u_plus_by_v = self._u_plus[order_v]
        else:
            self._u_plus = np.array([self.gate.u_on_plus], dtype=np.float64)
            self._v_plus_by_u = np.array([self.gate.v_on_plus], dtype=np.float64)
            self._v_plus_sorted = self._v_plus_by_u
            self._u_plus_by_v = self._u_plus

        # Backward - table normalized to ascending positive magnitudes
        u_m = np.abs(np.asarray(self.forward.u_minus, dtype=np.float64))
        v_m = np.abs(np.asarray(self.forward.v_minus, dtype=np.float64))
        if len(u_m) > 0:
            order_um = np.argsort(u_m)
            self._u_minus_mag = u_m[order_um]
            self._v_minus_mag_by_u = v_m[order_um]
            order_vm = np.argsort(self._v_minus_mag_by_u)
            self._v_minus_mag_sorted = self._v_minus_mag_by_u[order_vm]
            self._u_minus_mag_by_v = self._u_minus_mag[order_vm]
        else:
            self._u_minus_mag = np.array([self.gate.u_on_minus], dtype=np.float64)
            self._v_minus_mag_by_u = np.array(
                [abs(self.gate.v_on_minus)], dtype=np.float64
            )
            self._v_minus_mag_sorted = self._v_minus_mag_by_u
            self._u_minus_mag_by_v = self._u_minus_mag

        # In-place yaw table sorted ascending by magnitude
        w_in = np.abs(np.asarray(self.yaw.w_inplace, dtype=np.float64))
        r_in = np.abs(np.asarray(self.yaw.r_inplace, dtype=np.float64))
        if len(w_in) > 0:
            order_w = np.argsort(w_in)
            self._w_in = w_in[order_w]
            self._r_in_by_w = r_in[order_w]
            order_r = np.argsort(self._r_in_by_w)
            self._r_in_sorted = self._r_in_by_w[order_r]
            self._w_in_by_r = self._w_in[order_r]
        else:
            self._w_in = np.array([self.gate.w_on_inplace], dtype=np.float64)
            self._r_in_by_w = np.array(
                [self.gate.w_on_inplace * self.yaw.K_omega], dtype=np.float64
            )
            self._r_in_sorted = self._r_in_by_w
            self._w_in_by_r = self._w_in

        # Stop distance table sorted ascending by speed
        sv = np.asarray(self.terminal.stop_v, dtype=np.float64)
        sd = np.asarray(self.terminal.stop_d, dtype=np.float64)
        if len(sv) > 0:
            order_s = np.argsort(sv)
            self._stop_v = sv[order_s]
            self._stop_d = sd[order_s]
        else:
            self._stop_v = np.array([0.0, 0.5], dtype=np.float64)
            self._stop_d = np.array([0.0, 0.5 * self.dynamics.tau_v], dtype=np.float64)

    # Convenience flat properties
    @property
    def u_on_plus(self) -> float:
        return float(self.gate.u_on_plus)

    @property
    def u_on_minus(self) -> float:
        return float(self.gate.u_on_minus)

    @property
    def vy_on_inplace(self) -> float:
        return float(self.gate.vy_on_inplace)

    @property
    def w_on_inplace(self) -> float:
        return float(self.gate.w_on_inplace)

    @property
    def tau_v(self) -> float:
        return float(self.dynamics.tau_v)

    @property
    def tau_psi(self) -> float:
        return float(self.yaw.tau_psi)

    @property
    def K_omega(self) -> float:
        return float(self.yaw.K_omega)

    @property
    def drift_r(self) -> float:
        return float(self.yaw.drift_r)

    @property
    def b_vy(self) -> float:
        return float(self.lateral.b_vy)

    @property
    def b_vy_std(self) -> float:
        return float(self.lateral.b_vy_std)

    @property
    def recommended_v_entry(self) -> float:
        return float(self.terminal.recommended_v_entry)

    @property
    def recommended_a_brk(self) -> float:
        return float(self.terminal.recommended_a_brk)

    @classmethod
    def default_rpo(cls) -> SE2KinematicModel:
        """Return model populated with empirical RPO humanoid defaults."""
        return cls()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SE2KinematicModel:
        """Construct model from an rpo_se2_kinematic_model_v1 dict."""
        schema = str(data.get("schema", SCHEMA_VERSION))
        g_raw = data.get("gate", {})
        f_raw = data.get("forward", {})
        d_raw = data.get("dynamics", {})
        l_raw = data.get("lateral", {})
        y_raw = data.get("yaw", {})
        t_raw = data.get("terminal", {})

        jump_raw = f_raw.get("jump", {})
        gate_def = GateParams()
        gate = GateParams(
            u_off_plus=float(g_raw.get("u_off_plus", gate_def.u_off_plus)),
            u_on_plus=float(g_raw.get("u_on_plus", gate_def.u_on_plus)),
            v_on_plus=float(
                g_raw.get("v_on_plus", jump_raw.get("v_on_plus", gate_def.v_on_plus))
            ),
            u_off_minus=float(g_raw.get("u_off_minus", gate_def.u_off_minus)),
            u_on_minus=float(g_raw.get("u_on_minus", gate_def.u_on_minus)),
            v_on_minus=float(
                g_raw.get("v_on_minus", jump_raw.get("v_on_minus", gate_def.v_on_minus))
            ),
            vy_on_inplace=float(g_raw.get("vy_on_inplace", gate_def.vy_on_inplace)),
            w_off_inplace=float(g_raw.get("w_off_inplace", gate_def.w_off_inplace)),
            w_on_inplace=float(g_raw.get("w_on_inplace", gate_def.w_on_inplace)),
        )

        fwd_def = ForwardParams()
        forward = ForwardParams(
            K_plus=float(f_raw.get("K_plus", fwd_def.K_plus)),
            K_minus=float(f_raw.get("K_minus", fwd_def.K_minus)),
            K_paired=float(f_raw.get("K_paired", f_raw.get("K", fwd_def.K_paired))),
            R2_plus=float(f_raw.get("R2_plus", fwd_def.R2_plus)),
            u_plus=[float(x) for x in f_raw.get("u_plus", fwd_def.u_plus)],
            v_plus=[float(x) for x in f_raw.get("v_plus", fwd_def.v_plus)],
            u_minus=[float(x) for x in f_raw.get("u_minus", fwd_def.u_minus)],
            v_minus=[float(x) for x in f_raw.get("v_minus", fwd_def.v_minus)],
        )

        prbs_raw = d_raw.get("prbs", {})
        dyn_def = DynamicsParams()
        dynamics = DynamicsParams(
            tau_v=float(d_raw.get("tau_v", dyn_def.tau_v)),
            td_v=float(d_raw.get("td_v", d_raw.get("ls_delay", dyn_def.td_v))),
            tau_prbs=float(
                d_raw.get("tau_prbs", prbs_raw.get("tau_prbs", dyn_def.tau_prbs))
            ),
            phase_disp_pct=float(
                d_raw.get("phase_disp_pct", d_raw.get("disp_pct", dyn_def.phase_disp_pct))
            ),
            gait_hz=float(d_raw.get("gait_hz", dyn_def.gait_hz)),
        )

        lat_def = LateralParams()
        lateral = LateralParams(
            K_vy_plus=float(l_raw.get("K_vy_plus", lat_def.K_vy_plus)),
            K_vy_minus=float(l_raw.get("K_vy_minus", lat_def.K_vy_minus)),
            K_vy=float(l_raw.get("K_vy", lat_def.K_vy)),
            b_vy=float(l_raw.get("b_vy", lat_def.b_vy)),
            b_vy_std=float(l_raw.get("b_vy_std", lat_def.b_vy_std)),
        )

        yaw_def = YawParams()
        yaw = YawParams(
            K_omega=float(y_raw.get("K_omega", yaw_def.K_omega)),
            K_plus=float(y_raw.get("K_plus", yaw_def.K_plus)),
            K_minus=float(y_raw.get("K_minus", yaw_def.K_minus)),
            tau_psi=float(y_raw.get("tau_psi", yaw_def.tau_psi)),
            drift_r=float(y_raw.get("drift_r", y_raw.get("drift_zero", yaw_def.drift_r))),
            w_inplace=[float(x) for x in y_raw.get("w_inplace", yaw_def.w_inplace)],
            r_inplace=[float(x) for x in y_raw.get("r_inplace", yaw_def.r_inplace)],
        )

        term_def = TerminalParams()
        terminal = TerminalParams(
            stop_v=[float(x) for x in t_raw.get("stop_v", term_def.stop_v)],
            stop_d=[float(x) for x in t_raw.get("stop_d", term_def.stop_d)],
            recommended_v_entry=float(
                t_raw.get("recommended_v_entry", term_def.recommended_v_entry)
            ),
            recommended_a_brk=float(
                t_raw.get("recommended_a_brk", term_def.recommended_a_brk)
            ),
        )

        return cls(
            gate=gate,
            forward=forward,
            dynamics=dynamics,
            lateral=lateral,
            yaw=yaw,
            terminal=terminal,
            schema=schema,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> SE2KinematicModel:
        """Load SE2KinematicModel from an rpo_se2_kinematic_model_v1 JSON file."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)

    @classmethod
    def load_default(cls) -> SE2KinematicModel:
        """Load packaged config/rpo_se2_model.json if present, else default_rpo()."""
        cfg_path = Path(__file__).resolve().parents[1] / "config" / "rpo_se2_model.json"
        if cfg_path.is_file():
            return cls.from_json(cfg_path)
        return cls.default_rpo()

    def to_dict(self) -> dict[str, Any]:
        """Serialize model to an rpo_se2_kinematic_model_v1 JSON-compatible dict."""
        return {
            "schema": self.schema,
            "gate": asdict(self.gate),
            "forward": asdict(self.forward),
            "dynamics": asdict(self.dynamics),
            "lateral": asdict(self.lateral),
            "yaw": asdict(self.yaw),
            "terminal": asdict(self.terminal),
        }

    # ------------------------------------------------------------------ Forward
    def v_ss(self, u_x: float) -> float:
        """Steady-state longitudinal velocity (m/s) for command u_x."""
        u = float(u_x)
        if u > 0.0:
            if u < self.gate.u_on_plus:
                return 0.0
            return _interp_sorted_pos(
                u, self._u_plus, self._v_plus_by_u, self.forward.K_plus
            )
        if u < 0.0:
            a = -u
            if a < self.gate.u_on_minus:
                return 0.0
            return -_interp_sorted_pos(
                a, self._u_minus_mag, self._v_minus_mag_by_u, abs(self.forward.K_minus)
            )
        return 0.0

    def vy_ss(self, u_y: float, walking: bool = True) -> float:
        """Steady-state lateral velocity (m/s) for command u_y."""
        u = float(u_y)
        K = self.lateral.K_vy_plus if u >= 0.0 else self.lateral.K_vy_minus
        if K <= 0.0:
            K = self.lateral.K_vy
        if walking:
            return float(K * u + self.lateral.b_vy)
        if abs(u) < self.gate.vy_on_inplace:
            return 0.0
        return float(K * u)

    def r_ss(self, u_w: float, walking: bool = True) -> float:
        """Steady-state yaw rate (rad/s) for command u_w."""
        w = float(u_w)
        if walking:
            return float(self.yaw.K_omega * w + self.yaw.drift_r)
        a = abs(w)
        if a < self.gate.w_on_inplace:
            return 0.0
        mag = _interp_sorted_pos(
            a, self._w_in, self._r_in_by_w, max(self.yaw.K_omega, 0.1)
        )
        return float(math.copysign(mag, w))

    def step_zoh(
        self, v: float, r: float, u_x: float, u_w: float, dt: float
    ) -> tuple[float, float]:
        """Exact zero-order-hold first-order step for (v, r) over dt."""
        dt_safe = max(float(dt), 1e-6)
        vt = self.v_ss(u_x)
        walking = (abs(float(u_x)) >= min(self.gate.u_on_plus, self.gate.u_on_minus)) or (
            abs(vt) > 1e-6
        )
        rt = self.r_ss(u_w, walking=walking)
        av = math.exp(-dt_safe / max(self.dynamics.tau_v, 1e-4))
        ar = math.exp(-dt_safe / max(self.yaw.tau_psi, 1e-4))
        v_next = vt + (float(v) - vt) * av
        r_next = rt + (float(r) - rt) * ar
        return float(v_next), float(r_next)

    def d_stop(self, v: float) -> float:
        """Empirical coast-to-stop distance (m) from longitudinal velocity v."""
        return float(np.interp(max(float(v), 0.0), self._stop_v, self._stop_d))

    # ------------------------------------------------------------------ Inverse
    def inverse_vx(
        self,
        v_des: float,
        deadband: float = 1e-3,
        vx_max: float = 0.55,
        vx_min: float = -0.35,
    ) -> float:
        """Map desired forward speed v_des (m/s) to a gate-safe command u_x."""
        vd = float(v_des)
        if abs(vd) <= deadband:
            return 0.0
        if vd > 0.0:
            lo = self.gate.u_on_plus + 0.008
            hi = max(float(vx_max), lo)
            u = _interp_sorted_pos(
                vd,
                self._v_plus_sorted,
                self._u_plus_by_v,
                1.0 / max(self.forward.K_plus, 0.2),
            )
            return float(np.clip(u, lo, hi))
        hi_neg = -(self.gate.u_on_minus + 0.008)
        lo_neg = min(float(vx_min), hi_neg)
        u_mag = _interp_sorted_pos(
            abs(vd),
            self._v_minus_mag_sorted,
            self._u_minus_mag_by_v,
            1.0 / max(abs(self.forward.K_minus), 0.2),
        )
        return float(np.clip(-u_mag, lo_neg, hi_neg))

    def inverse_vy(
        self,
        vy_des: float,
        vx_des: float = 0.0,
        walking: bool = True,
        vy_max: float = 0.30,
        deadband: float = 1e-3,
    ) -> float:
        """Map desired lateral velocity vy_des (m/s) to command u_y."""
        vyd = float(vy_des)
        compensate = (
            bool(walking)
            and (float(vx_des) > 0.15)
            and (abs(self.lateral.b_vy) > 1.5 * max(self.lateral.b_vy_std, 1e-4))
        )
        if not compensate and abs(vyd) <= deadband:
            return 0.0
        target = vyd - self.lateral.b_vy if compensate else vyd
        if abs(target) <= 1e-4:
            return 0.0
        K = self.lateral.K_vy_plus if target >= 0.0 else self.lateral.K_vy_minus
        if K <= 0.0:
            K = self.lateral.K_vy
        u_y = target / max(K, 0.1)
        if not walking and abs(vyd) > deadband:
            min_u = self.gate.vy_on_inplace + 0.008
            u_y = math.copysign(max(abs(u_y), min_u), u_y)
        return float(np.clip(u_y, -float(vy_max), float(vy_max)))

    def inverse_wz(
        self,
        r_des: float,
        walking: bool = True,
        deadband: float = 1e-2,
        wz_max: float = 0.70,
    ) -> float:
        """Map desired yaw rate r_des (rad/s) to gate-safe command u_w."""
        rd = float(r_des)
        if abs(rd) <= deadband:
            return 0.0
        w_lim = float(wz_max)
        if walking:
            u_w = (rd - self.yaw.drift_r) / max(self.yaw.K_omega, 0.1)
            return float(np.clip(u_w, -w_lim, w_lim))
        lo = self.gate.w_on_inplace + 0.015
        hi = max(w_lim, lo)
        u_mag = _interp_sorted_pos(
            abs(rd),
            self._r_in_sorted,
            self._w_in_by_r,
            1.0 / max(self.yaw.K_omega, 0.1),
        )
        u_mag = float(np.clip(u_mag, lo, hi))
        return float(math.copysign(u_mag, rd))
