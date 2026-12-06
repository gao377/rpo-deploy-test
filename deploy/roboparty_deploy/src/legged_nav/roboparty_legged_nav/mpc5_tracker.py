"""Quintic spline generator and 5-state ZOH MPC / pure-NumPy Stanley path tracker."""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np

try:
    from scipy.optimize import minimize
except ImportError:  # pragma: no cover - optional on RDK X5
    minimize = None  # type: ignore[assignment]

from roboparty_legged_nav.kinematic_model import SE2KinematicModel


def _wrap_pi(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians to [-pi, pi)."""
    arr = np.asarray(angle, dtype=np.float64)
    wrapped = (arr + np.pi) % (2.0 * np.pi) - np.pi
    if np.ndim(angle) == 0:
        return float(wrapped)
    return wrapped


def _seg_quintic_coeff(
    p0: np.ndarray, p1: np.ndarray, m0: np.ndarray, m1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute degree-5 Hermite coefficients with zero endpoint second derivatives."""
    A = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 6.0, 12.0, 20.0],
        ],
        dtype=np.float64,
    )
    ax = np.linalg.solve(A, np.array([p0[0], p1[0], m0[0], m1[0], 0.0, 0.0]))
    ay = np.linalg.solve(A, np.array([p0[1], p1[1], m0[1], m1[1], 0.0, 0.0]))
    return ax, ay


def quintic_path(
    waypoints: Sequence[Any] | np.ndarray, ds: float = 0.02, per_seg: int = 120
) -> np.ndarray:
    """Generate a C2 quintic Hermite spline resampled at arc-length step ds."""
    if len(waypoints) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if hasattr(waypoints[0], "x") and hasattr(waypoints[0], "y"):
        pts_raw = np.array([[float(w.x), float(w.y)] for w in waypoints], dtype=np.float64)
    else:
        pts_raw = np.asarray(waypoints, dtype=np.float64)[:, :2]

    n = len(pts_raw)
    if n < 2:
        return pts_raw.copy()

    tangents = np.zeros_like(pts_raw)
    for i in range(n):
        if i == 0:
            tangents[i] = 0.5 * (pts_raw[1] - pts_raw[0])
        elif i == n - 1:
            tangents[i] = 0.5 * (pts_raw[-1] - pts_raw[-2])
        else:
            tangents[i] = 0.5 * (pts_raw[i + 1] - pts_raw[i - 1])

    seg_pts: list[np.ndarray] = []
    t_grid = np.linspace(0.0, 1.0, max(int(per_seg), 10))
    for i in range(n - 1):
        ax, ay = _seg_quintic_coeff(
            pts_raw[i], pts_raw[i + 1], tangents[i], tangents[i + 1]
        )
        x = np.polyval(ax[::-1], t_grid)
        y = np.polyval(ay[::-1], t_grid)
        seg_pts.append(np.column_stack([x, y]))

    dense = np.vstack(seg_pts)
    seg_len = np.hypot(*np.diff(dense, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(s[-1])
    if total < 1e-9:
        return pts_raw[:1].copy()

    ds_safe = max(float(ds), 1e-3)
    gs = np.arange(0.0, total, ds_safe)
    out = np.column_stack(
        [np.interp(gs, s, dense[:, 0]), np.interp(gs, s, dense[:, 1])]
    )
    if float(np.hypot(*(out[-1] - pts_raw[-1]))) > 1e-6:
        out = np.vstack([out, pts_raw[-1:]])
    return out


class PathRef:
    """Arc-length parameterized 2D path with tangent heading and curvature."""

    def __init__(self, pts: Sequence[Sequence[float]] | np.ndarray, ds: float = 0.02) -> None:
        self.p = np.asarray(pts, dtype=np.float64)[:, :2]
        if len(self.p) < 2:
            raise ValueError("PathRef requires at least 2 points.")
        seg = np.hypot(*np.diff(self.p, axis=0).T)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.total = float(self.s[-1])
        n = max(int(self.total / max(float(ds), 1e-3)) + 2, 3)
        self._gs = np.linspace(0.0, self.total, n)
        self._gx = np.interp(self._gs, self.s, self.p[:, 0])
        self._gy = np.interp(self._gs, self.s, self.p[:, 1])
        tx = np.gradient(self._gx)
        ty = np.gradient(self._gy)
        self._ga = np.arctan2(ty, tx)
        ang = np.unwrap(self._ga)
        self._ds = self.total / max(n - 1, 1)
        self._gk = np.gradient(ang) / max(self._ds, 1e-9)

    def at(self, s: float) -> tuple[float, float, float]:
        i = int(np.clip(round(float(s) / max(self._ds, 1e-9)), 0, len(self._gs) - 1))
        return float(self._gx[i]), float(self._gy[i]), float(self._ga[i])

    def kappa(self, s: float) -> float:
        i = int(np.clip(round(float(s) / max(self._ds, 1e-9)), 0, len(self._gs) - 1))
        return float(self._gk[i])

    def kappa_fast(self, s: float) -> float:
        i = int(s / self._ds) if self._ds > 1e-9 else 0
        if i < 0:
            i = 0
        elif i >= len(self._gk):
            i = len(self._gk) - 1
        return float(self._gk[i])

    def project(self, x: float, y: float) -> tuple[float, float]:
        """Return (s, e) where e is left-positive cross-track error."""
        p_xy = np.array([float(x), float(y)], dtype=np.float64)
        a = self.p[:-1]
        b = self.p[1:]
        ab = b - a
        l2 = np.sum(ab * ab, axis=1)
        safe_l2 = np.where(l2 > 1e-12, l2, 1.0)
        t = np.clip(np.sum((p_xy[None, :] - a) * ab, axis=1) / safe_l2, 0.0, 1.0)
        t = np.where(l2 > 1e-12, t, 0.0)
        q = a + t[:, None] * ab
        diff = p_xy[None, :] - q
        d2 = np.sum(diff * diff, axis=1)
        idx = int(np.argmin(d2))
        ab_i = ab[idx]
        ang = math.atan2(float(ab_i[1]), float(ab_i[0]))
        e = -math.sin(ang) * float(diff[idx, 0]) + math.cos(ang) * float(diff[idx, 1])
        s_val = float(self.s[idx] + t[idx] * math.sqrt(float(l2[idx])))
        return s_val, float(e)


def _build_fast_vss(model: SE2KinematicModel):
    """Build scalar fast v_ss(u >= 0) table lookup matching model.v_ss."""
    xs = [float(x) for x in model._u_plus]
    ys = [float(y) for y in model._v_plus_by_u]
    gate = float(model.gate.u_on_plus)
    k_plus = float(model.forward.K_plus)
    n = len(xs)
    hi = xs[-1]

    def f(u: float) -> float:
        if u < gate:
            return 0.0
        if u <= xs[0]:
            return ys[0]
        if u >= hi:
            return ys[-1] + k_plus * (u - hi)
        for i in range(1, n):
            if u <= xs[i]:
                return ys[i - 1] + (ys[i] - ys[i - 1]) * (u - xs[i - 1]) / (
                    xs[i] - xs[i - 1]
                )
        return ys[-1]

    return f


class _StanleyPathFallback:
    """Pure-NumPy Stanley + braking-parabola fallback for curved paths."""

    def __init__(
        self,
        ref: PathRef,
        model: SE2KinematicModel,
        v_max: float,
        u_max: float,
        w_max: float,
        v_entry: float,
        r_latch: float,
        a_brk: float,
        k_ct: float = 1.6,
        yaw_gain: float = 2.4,
        a_lat: float = 0.55,
    ) -> None:
        self.ref = ref
        self.model = model
        self.v_max = v_max
        self.u_max = u_max
        self.w_max = w_max
        self.v_entry = v_entry
        self.r_latch = r_latch
        self.a_brk = a_brk
        self.k_ct = k_ct
        self.yaw_gain = yaw_gain
        self.a_lat = a_lat

    def __call__(self, x: float, y: float, psi: float) -> tuple[float, float]:
        s, e = self.ref.project(x, y)
        rem = max(self.ref.total - s - self.r_latch, 0.0)
        _, _, tang = self.ref.at(s)
        kappa = self.ref.kappa_fast(min(s + 0.12, self.ref.total))

        v_des = min(
            self.v_max,
            math.sqrt(self.v_entry ** 2 + 2.0 * self.a_brk * rem),
        )
        if abs(kappa) > 1e-3:
            v_des = min(v_des, math.sqrt(self.a_lat / abs(kappa)))

        u_x = self.model.inverse_vx(v_des, vx_max=self.u_max)
        delta = -math.atan2(self.k_ct * e, max(v_des, 0.22))
        delta = max(-0.5, min(0.5, delta))
        if rem < 0.25:
            delta = 0.0

        desired_psi = float(_wrap_pi(tang + delta))
        r_des = self.yaw_gain * float(_wrap_pi(desired_psi - psi)) + kappa * v_des
        u_w = self.model.inverse_wz(r_des, walking=True, wz_max=self.w_max)
        return u_x, u_w


class MPC5Tracker:
    """5-state event-triggered terminal-set MPC with pure-NumPy Stanley fallback."""

    def __init__(
        self,
        path: Sequence[Sequence[float]] | np.ndarray,
        model: SE2KinematicModel | None = None,
        H: int = 30,
        dt: float = 0.1,
        knots: int = 7,
        replan: float = 0.10,
        v_max: float = 0.55,
        u_max: float = 0.55,
        w_max: float = 0.70,
        v_entry: float | None = None,
        r_latch: float | None = None,
        a_brk: float | None = None,
        latch_bias: float = 0.0,
        w_e: float = 25.0,
        w_pe: float = 20.0,
        w_v: float = 25.0,
        w_u: float = 0.02,
        w_du: float = 4.0,
        w_r: float = 0.02,
        w_far: float = 2.0,
        w_te: float = 20.0,
        w_tp: float = 20.0,
        w_tv: float = 6.0,
        term_tol: tuple[float, float, float] = (0.030, 0.045, 0.050),
        r_act: float = 1.85,
        maxiter: int = 10,
        fallback: Any = None,
        verbose: bool = False,
    ) -> None:
        self.model = model if model is not None else SE2KinematicModel.default_rpo()
        self.ref = PathRef(path)
        self.L = self.ref.total
        self.H = int(H)
        self.dt = float(dt)
        self.knots = int(knots)
        self.replan = float(replan)
        self.v_max = float(v_max)
        self.u_max = float(u_max)
        self.w_max = float(w_max)
        self.v_entry = (
            float(v_entry)
            if v_entry is not None
            else float(self.model.recommended_v_entry)
        )
        self.a_brk = (
            float(a_brk)
            if a_brk is not None
            else float(self.model.recommended_a_brk)
        )
        self.r_latch = (
            float(r_latch)
            if r_latch is not None
            else max(0.04, float(self.model.d_stop(self.v_entry)))
        )
        self.latch_bias = float(latch_bias)

        self.gate = float(self.model.u_on_plus)
        self.tau = max(float(self.model.tau_v), 1e-4)
        self.Kw = float(self.model.K_omega)
        self.tpsi = max(float(self.model.tau_psi), 1e-4)
        self.drift_r = float(self.model.drift_r)
        self._av = math.exp(-self.dt / self.tau)
        self._ar = math.exp(-self.dt / self.tpsi)
        self._vss_fast = _build_fast_vss(self.model)

        self.w_e, self.w_pe, self.w_v = float(w_e), float(w_pe), float(w_v)
        self.w_u, self.w_du, self.w_r = float(w_u), float(w_du), float(w_r)
        self.w_far = float(w_far)
        self.w_te, self.w_tp, self.w_tv = float(w_te), float(w_tp), float(w_tv)
        self.tol_e, self.tol_p, self.tol_v = (float(x) for x in term_tol)
        self.r_act = float(r_act)
        self.maxiter = int(maxiter)
        self.verbose = bool(verbose)

        self._stanley = (
            fallback
            if fallback is not None
            else _StanleyPathFallback(
                ref=self.ref,
                model=self.model,
                v_max=self.v_max,
                u_max=self.u_max,
                w_max=self.w_max,
                v_entry=self.v_entry,
                r_latch=self.r_latch,
                a_brk=self.a_brk,
            )
        )

        u_init = min(max(0.30, self.gate + 0.05), self.u_max)
        self.X = np.column_stack(
            [np.full(self.knots, u_init), np.zeros(self.knots)]
        ).ravel()
        self.last_t = -1e9
        self._t_last_call: float | None = None
        self._u = 0.0
        self._w = 0.0
        self._v_est = 0.0
        self._r_est = 0.0
        self._psi_prev: float | None = None
        self._t_prev = 0.0
        self.solve_ms: list[float] = []
        self.n_term = 0
        self.n_soft = 0
        self.n_fail = 0
        self.n_call = 0
        self.last_ok = ""

    def _expand(self, X: np.ndarray) -> np.ndarray:
        k = np.asarray(X, dtype=np.float64).reshape(self.knots, 2)
        idx = np.linspace(0.0, self.knots - 1.0, self.H)
        grid = np.arange(self.knots, dtype=np.float64)
        return np.column_stack(
            [np.interp(idx, grid, k[:, 0]), np.interp(idx, grid, k[:, 1])]
        )

    def _rollout(self, z0: np.ndarray, U: np.ndarray) -> np.ndarray:
        H, dt = self.H, self.dt
        s, e, pe, v, r = (float(val) for val in z0)
        av = self._av
        ar = self._ar
        Kw, dr = self.Kw, self.drift_r
        kap_of = self.ref.kappa_fast
        vss = self._vss_fast
        out = [(s, e, pe, v, r)]
        pi = math.pi
        for k in range(H):
            u = float(U[k, 0])
            w = float(U[k, 1])
            vt = vss(u)
            rt = Kw * w + dr
            v2 = vt + (v - vt) * av
            r2 = rt + (r - rt) * ar
            c = math.cos(pe)
            sn = math.sin(pe)
            ds = v2 * dt * c
            s = s + ds
            e = e + v2 * dt * sn
            pe = pe + r2 * dt - kap_of(s) * ds
            while pe > pi:
                pe -= 2.0 * pi
            while pe < -pi:
                pe += 2.0 * pi
            v = v2
            r = r2
            out.append((s, e, pe, v, r))
        return np.asarray(out, dtype=np.float64)

    def _vref(self, s: np.ndarray) -> np.ndarray:
        rem = np.maximum(self.L - s, 0.0)
        return np.clip(
            np.sqrt(
                self.v_entry ** 2 + 2.0 * self.a_brk * np.maximum(rem - 0.10, 0.0)
            ),
            self.v_entry,
            self.v_max,
        )

    def _term_index(self, Z: np.ndarray) -> int | None:
        s_arr = self.L - self.r_latch + self.latch_bias
        idx = np.nonzero(Z[:, 0] >= s_arr)[0]
        if idx.size == 0:
            return None
        return int(idx[0])

    def _terminal_metrics(self, Z: np.ndarray) -> tuple[float, float, float] | None:
        k = self._term_index(Z)
        if k is None or k == 0:
            return None
        return float(Z[k, 1]), float(_wrap_pi(Z[k, 2])), float(Z[k, 3])

    def _cost(self, X: np.ndarray, z0: np.ndarray) -> float:
        U = self._expand(X)
        Z = self._rollout(z0, U)
        s, e, pe, v, r = Z[:-1, 0], Z[:-1, 1], Z[:-1, 2], Z[:-1, 3], Z[:-1, 4]
        vr = self._vref(s)
        J = float(
            np.sum(
                self.w_e * e ** 2
                + self.w_pe * pe ** 2
                + self.w_v * (v - vr) ** 2
                + self.w_r * r ** 2
            )
        )
        J += self.w_u * float(np.sum(U[:, 0] ** 2 + 0.05 * U[:, 1] ** 2))
        J += self.w_du * float(np.sum(np.diff(U, axis=0) ** 2))
        tm = self._terminal_metrics(Z)
        if tm is not None:
            eT, pT, vT = tm
            J += (
                self.w_te * (eT / 0.02) ** 2
                + self.w_tp * (pT / 0.0175) ** 2
                + self.w_tv * ((vT - self.v_entry) / 0.10) ** 2
            )
        else:
            J += self.w_far * ((self.L - Z[-1, 0]) / 0.5) ** 2
        return float(J)

    def _cons(self, X: np.ndarray, z0: np.ndarray) -> np.ndarray:
        Z = self._rollout(z0, self._expand(X))
        tm = self._terminal_metrics(Z)
        if tm is None:
            return np.array([1.0, 1.0, 1.0], dtype=np.float64)
        eT, pT, vT = tm
        return np.array(
            [
                self.tol_e - abs(eT),
                self.tol_p - abs(pT),
                self.tol_v - abs(vT - self.v_entry),
            ],
            dtype=np.float64,
        )

    def _solve(self, z0: np.ndarray, cons: bool):
        if minimize is None:
            return None
        u_lo = min(self.gate + 0.008, self.u_max)
        lb = [u_lo, -self.w_max] * self.knots
        ub = [self.u_max, self.w_max] * self.knots
        x0 = np.clip(self.X, lb, ub)
        res = minimize(
            self._cost,
            x0,
            args=(z0,),
            method="SLSQP",
            bounds=list(zip(lb, ub)),
            constraints=(
                [{"type": "ineq", "fun": self._cons, "args": (z0,)}]
                if cons
                else []
            ),
            options={"maxiter": self.maxiter, "ftol": 1e-3, "disp": False},
        )
        if res.status in (1, 9):
            if cons:
                res.success = bool(np.min(self._cons(res.x, z0)) >= -0.005)
            else:
                res.success = True
        return res

    def plan(self, z0: np.ndarray, remaining: float) -> tuple[float, float] | None:
        """Solve MPC5 for one step; returns (u_x, u_w) or None to trigger fallback."""
        if minimize is None:
            self.n_call += 1
            self.n_fail += 1
            self.last_ok = "stanley_no_scipy"
            return None

        t0 = time.perf_counter()
        self.n_call += 1
        act = remaining <= self.r_act
        mode = None
        res = self._solve(z0, True) if act else None
        if res is not None and res.success:
            mode = "term"
        if res is None or not res.success:
            res2 = self._solve(z0, False)
            if res2 is not None and res2.success:
                res, mode = res2, "soft"
        self.solve_ms.append((time.perf_counter() - t0) * 1e3)

        if res is None or not res.success:
            self.n_fail += 1
            self.last_ok = "fail"
            return None

        self.X = np.asarray(res.x, dtype=np.float64)
        self.last_ok = str(mode)
        if mode == "term":
            self.n_term += 1
        else:
            self.n_soft += 1
        K = self.X.reshape(self.knots, 2)
        return float(K[0, 0]), float(K[0, 1])

    def should_latch(self, dist: float) -> bool:
        """Return True when robot enters terminal coast-to-stop latch radius."""
        return float(dist) <= self.r_latch

    def __call__(
        self,
        t: float,
        x: float,
        y: float,
        psi: float,
        v: float | None = None,
        r: float | None = None,
    ) -> tuple[float, float, float]:
        """Compute body-frame command (u_x, u_y, u_w) at time t and pose (x, y, psi)."""
        t_f = float(t)
        x_f = float(x)
        y_f = float(y)
        psi_f = float(psi)

        dist_goal = math.hypot(
            float(self.ref.p[-1, 0]) - x_f, float(self.ref.p[-1, 1]) - y_f
        )
        if self.should_latch(dist_goal):
            self._u = 0.0
            self._w = 0.0
            self._t_last_call = t_f
            return 0.0, 0.0, 0.0

        if v is not None:
            self._v_est = float(v)
        if r is not None:
            self._r_est = float(r)

        if t_f - self.last_t >= self.replan - 1e-9:
            if r is None:
                if self._psi_prev is not None and t_f > self._t_prev:
                    r_use = float(
                        _wrap_pi(psi_f - self._psi_prev) / max(t_f - self._t_prev, 1e-3)
                    )
                else:
                    r_use = self._r_est
            else:
                r_use = float(r)

            self._psi_prev = psi_f
            self._t_prev = t_f
            self.last_t = t_f

            s, e = self.ref.project(x_f, y_f)
            _, _, ang = self.ref.at(s)
            z0 = np.array(
                [
                    s,
                    e,
                    float(_wrap_pi(psi_f - ang)),
                    float(self._v_est),
                    float(np.clip(r_use, -2.0, 2.0)),
                ],
                dtype=np.float64,
            )

            out: tuple[float, float] | None = None
            try:
                out = self.plan(z0, self.L - s)
            except Exception as exc:  # noqa: BLE001
                if self.verbose:
                    print(f"[mpc5_tracker] solve error: {exc}")
                out = None

            if out is None:
                self._u, self._w = self._stanley(x_f, y_f, psi_f)
            else:
                self._u, self._w = out

        if self._t_last_call is not None and t_f > self._t_last_call:
            dt_step = t_f - self._t_last_call
            if v is None or r is None:
                v_next, r_next = self.model.step_zoh(
                    self._v_est, self._r_est, self._u, self._w, dt_step
                )
                if v is None:
                    self._v_est = v_next
                if r is None:
                    self._r_est = r_next
        self._t_last_call = t_f

        return float(self._u), 0.0, float(self._w)
