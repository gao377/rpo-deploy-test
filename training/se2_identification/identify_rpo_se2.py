#!/usr/bin/env python3
"""Full SE(2) Kinematic Identification Suite (E1..E6) for RoboParty RPO v2.

Runs in parallel via ProcessPoolExecutor(max_workers=12) on CPU MuJoCo 250 Hz FP64
+ ONNX policy.onnx (50 Hz, 780-dim frame_major), and writes:
  - sim2sim_results/se2_id/fit_se2.json
  - sim2sim_results/se2_id/audit_rpo.json
  - sim2sim_results/se2_id/fig_rpo_se2_id.png
  - deploy/roboparty_deploy/src/legged_nav/config/rpo_se2_model.json
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from plant_rpo import PlantRPO, _find_repo_root  # noqa: E402

_WORKER_PLANT: PlantRPO | None = None
_WORKER_CFG_PATH: str | None = None


def _init_worker(plant_cfg_path: str) -> None:
    global _WORKER_PLANT, _WORKER_CFG_PATH
    _WORKER_CFG_PATH = plant_cfg_path
    _WORKER_PLANT = PlantRPO(cfg_path=plant_cfg_path, seed=0)


def _get_plant(plant_cfg_path: str) -> PlantRPO:
    global _WORKER_PLANT, _WORKER_CFG_PATH
    if _WORKER_PLANT is None or _WORKER_CFG_PATH != plant_cfg_path:
        _init_worker(plant_cfg_path)
    assert _WORKER_PLANT is not None
    return _WORKER_PLANT


def _lp(x: np.ndarray, w: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if w <= 1:
        return arr
    return np.convolve(arr, np.ones(w, dtype=np.float64) / float(w), mode="same")


def _seg(t: np.ndarray, y: np.ndarray, lo: float, hi: float) -> tuple[float, float, int]:
    m = (t >= lo) & (t < hi)
    if not np.any(m):
        return 0.0, 0.0, 0
    return float(np.mean(y[m])), float(np.std(y[m])), int(np.sum(m))


def _m_sequence(order: int = 7, seed: int = 1) -> np.ndarray:
    reg = seed & ((1 << order) - 1) or 1
    seq = []
    for _ in range((1 << order) - 1):
        seq.append(1.0 if (reg & 1) else -1.0)
        fb = ((reg >> (order - 1)) ^ (reg >> (order - 2))) & 1
        reg = ((reg << 1) | fb) & ((1 << order) - 1)
    return np.asarray(seq, dtype=np.float64)


def _welch(u: np.ndarray, y: np.ndarray, dt: float, seg_s: float, overlap: float = 0.5):
    L = int(round(seg_s / dt))
    step = max(1, int(round(L * (1.0 - overlap))))
    n = min(u.size, y.size)
    win = np.hanning(L)
    Suu = Suy = Syy = None
    k = 0
    for s in range(0, n - L + 1, step):
        uu = u[s : s + L] - np.mean(u[s : s + L])
        yy = y[s : s + L] - np.mean(y[s : s + L])
        U = np.fft.rfft(uu * win)
        Y = np.fft.rfft(yy * win)
        if Suu is None:
            Suu = np.zeros_like(U, dtype=np.float64)
            Suy = np.zeros_like(U, dtype=np.complex128)
            Syy = np.zeros_like(U, dtype=np.float64)
        Suu += np.abs(U) ** 2
        Suy += np.conj(U) * Y
        Syy += np.abs(Y) ** 2
        k += 1
    if k == 0 or Suu is None or Suy is None or Syy is None:
        raise RuntimeError("Welch segment length exceeds signal length")
    f = np.fft.rfftfreq(L, dt)
    return f, Suu / k, Suy / k, Syy / k


def _fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Return (K_origin, slope, intercept, R2_affine)."""
    K0 = float((x @ y) / max(float(x @ x), 1e-12))
    A = np.column_stack([x, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    denom = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum((y - pred) ** 2) / max(denom, 1e-12))
    return K0, float(coef[0]), float(coef[1]), r2


def _make_strictly_monotone(xs: list[float], ys: list[float], min_step: float = 1e-4) -> tuple[list[float], list[float]]:
    """Sort by x, deduplicate, apply isotonic PAVA on y, and enforce strict monotonicity."""
    paired = sorted(zip(xs, ys), key=lambda p: p[0])
    dedup_x: list[float] = []
    dedup_y: list[float] = []
    for x, y in paired:
        if dedup_x and abs(x - dedup_x[-1]) < 1e-9:
            dedup_y[-1] = 0.5 * (dedup_y[-1] + y)
        else:
            dedup_x.append(float(x))
            dedup_y.append(float(y))

    if len(dedup_x) <= 1:
        return dedup_x, dedup_y

    # Pool Adjacent Violators Algorithm (non-decreasing)
    blocks: list[list[float]] = [[y, 1.0] for y in dedup_y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            w_sum = blocks[i][1] + blocks[i + 1][1]
            v_avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w_sum
            blocks[i : i + 2] = [[v_avg, w_sum]]
            if i > 0:
                i -= 1
        else:
            i += 1
    mono_y: list[float] = []
    for val, cnt in blocks:
        mono_y.extend([val] * int(round(cnt)))

    # Enforce strictly increasing y
    for idx in range(1, len(mono_y)):
        if mono_y[idx] <= mono_y[idx - 1]:
            mono_y[idx] = mono_y[idx - 1] + min_step

    return [round(x, 6) for x in dedup_x], [round(y, 6) for y in mono_y]


# ------------------------------------------------------------------ Worker tasks

def _sim_const_task(args: tuple[str, float, float, float, float, tuple[float, float], int]) -> dict[str, Any]:
    plant_cfg, vx, vy, wz, seconds, win, lp_w = args
    plant = _get_plant(plant_cfg)
    plant.reset()
    n_steps = int(round(seconds / plant.dt))
    t_arr = np.empty(n_steps, dtype=np.float64)
    vx_arr = np.empty(n_steps, dtype=np.float64)
    vy_arr = np.empty(n_steps, dtype=np.float64)
    wz_arr = np.empty(n_steps, dtype=np.float64)
    g0_arr = np.empty(n_steps, dtype=np.float64)
    g1_arr = np.empty(n_steps, dtype=np.float64)
    h_min = 99.0
    for k in range(n_steps):
        r = plant.step_control(vx, vy, wz)
        t_arr[k] = r["t"]
        vx_arr[k] = r["vx_b"]
        vy_arr[k] = r["vy_b"]
        wz_arr[k] = r["yaw_rate"]
        g0_arr[k] = r["gait0"]
        g1_arr[k] = r["gait1"]
        if r["base_h"] < h_min:
            h_min = r["base_h"]

    vx_lp = _lp(vx_arr, lp_w)
    vy_lp = _lp(vy_arr, lp_w)
    wz_lp = _lp(wz_arr, lp_w)
    vx_m, vx_sd, n_w = _seg(t_arr, vx_lp, win[0], win[1])
    vy_m, vy_sd, _ = _seg(t_arr, vy_lp, win[0], win[1])
    wz_m, wz_sd, _ = _seg(t_arr, wz_lp, win[0], win[1])

    m = (t_arr >= win[0]) & (t_arr < win[1])
    g0_m = g0_arr[m]
    t_m = t_arr[m]
    edges = np.where((g0_m[:-1] < 0.5) & (g0_m[1:] >= 0.5))[0]
    gait_hz = float(1.0 / np.median(np.diff(t_m[edges]))) if len(edges) >= 2 else 0.0

    return {
        "vx_cmd": float(vx),
        "vy_cmd": float(vy),
        "wz_cmd": float(wz),
        "vx_mean": vx_m,
        "vx_std": vx_sd,
        "vx_se": float(vx_sd / np.sqrt(max(n_w, 1))),
        "vy_mean": vy_m,
        "vy_std": vy_sd,
        "vy_se": float(vy_sd / np.sqrt(max(n_w, 1))),
        "wz_mean": wz_m,
        "wz_std": wz_sd,
        "wz_se": float(wz_sd / np.sqrt(max(n_w, 1))),
        "gait_active": float(np.mean((g0_m < 0.5) | (g1_arr[m] < 0.5))),
        "gait_hz": gait_hz,
        "base_h_min": float(h_min),
    }


def _sim_step_rise_task(args: tuple[str, float, float, float, float, int]) -> dict[str, Any]:
    plant_cfg, base_u, target_u, t_step, seconds, lp_w = args
    plant = _get_plant(plant_cfg)
    plant.reset()
    n_steps = int(round(seconds / plant.dt))
    t_arr = np.empty(n_steps, dtype=np.float64)
    vx_arr = np.empty(n_steps, dtype=np.float64)
    g0_arr = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        u = base_u if (k * plant.dt) < t_step else target_u
        r = plant.step_control(u, 0.0, 0.0)
        t_arr[k] = r["t"]
        vx_arr[k] = r["vx_b"]
        g0_arr[k] = r["gait0"]
    return {"t": t_arr, "vx_b": vx_arr, "vx_lp": _lp(vx_arr, lp_w), "g0": g0_arr, "t_step": t_step}


def _sim_prbs_task(args: tuple[str, float, float, float, int, int, int, float]) -> dict[str, Any]:
    plant_cfg, u0, amp, tb, order, repeats, seed, settle = args
    plant = _get_plant(plant_cfg)
    plant.reset()
    bits = _m_sequence(order=order, seed=seed)
    seconds = settle + repeats * bits.size * tb
    n_steps = int(round(seconds / plant.dt))
    t_arr = np.empty(n_steps, dtype=np.float64)
    u_arr = np.empty(n_steps, dtype=np.float64)
    vx_arr = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        t_now = k * plant.dt
        if t_now < settle:
            u = u0
        else:
            b_idx = int((t_now - settle) / tb) % bits.size
            u = u0 + amp * float(bits[b_idx])
        r = plant.step_control(u, 0.0, 0.0)
        t_arr[k] = r["t"]
        u_arr[k] = r["cmd_x"]
        vx_arr[k] = r["vx_b"]
    return {"t": t_arr, "cmd_x": u_arr, "vx_b": vx_arr, "dt": plant.dt}


def _sim_e4_walk_task(args: tuple[str, float, float, int, float]) -> dict[str, Any]:
    plant_cfg, carrier, amp, sg, seconds = args
    plant = _get_plant(plant_cfg)
    plant.reset()
    n_steps = int(round(seconds / plant.dt))
    t_arr = np.empty(n_steps, dtype=np.float64)
    w_arr = np.empty(n_steps, dtype=np.float64)
    yaw_arr = np.empty(n_steps, dtype=np.float64)
    cmd_arr = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        t_now = k * plant.dt
        if t_now < 4.0:
            psi_cmd = 0.0
        elif t_now < 8.0:
            psi_cmd = sg * amp
        elif t_now < 12.0:
            psi_cmd = 0.0
        else:
            psi_cmd = -sg * amp
        r = plant.step_control(carrier, 0.0, psi_cmd)
        t_arr[k] = r["t"]
        w_arr[k] = r["yaw_rate"]
        yaw_arr[k] = r["yaw"]
        cmd_arr[k] = r["cmd_psi"]
    return {"t": t_arr, "yaw_rate": w_arr, "yaw": yaw_arr, "cmd_psi": cmd_arr, "amp": amp, "sign": sg}


def _sim_e6_stop_task(args: tuple[str, float, float, float, int]) -> dict[str, Any]:
    plant_cfg, u_cmd, t0, seconds, lp_w = args
    plant = _get_plant(plant_cfg)
    plant.reset()
    n_steps = int(round(seconds / plant.dt))
    t_arr = np.empty(n_steps, dtype=np.float64)
    vx_arr = np.empty(n_steps, dtype=np.float64)
    x_arr = np.empty(n_steps, dtype=np.float64)
    y_arr = np.empty(n_steps, dtype=np.float64)
    yaw_arr = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        t_now = k * plant.dt
        u = u_cmd if t_now < t0 else 0.0
        r = plant.step_control(u, 0.0, 0.0)
        t_arr[k] = r["t"]
        vx_arr[k] = r["vx_b"]
        x_arr[k] = r["x"]
        y_arr[k] = r["y"]
        yaw_arr[k] = r["yaw"]

    vx_lp = _lp(vx_arr, lp_w)
    v_ss = float(np.mean(vx_lp[(t_arr >= 2.0) & (t_arr < t0 - 0.1)]))

    def _cross(frac: float) -> float | None:
        hit = np.where((t_arr > t0) & (np.abs(vx_lp) < frac * abs(v_ss)))[0]
        return float(t_arr[hit[0]] - t0) if len(hit) else None

    t50 = _cross(0.5)
    t10 = _cross(0.1)

    i0 = int(np.argmin(np.abs(t_arr - t0)))
    yaw0 = float(yaw_arr[i0])
    dx = float(x_arr[-1] - x_arr[i0])
    dy = float(y_arr[-1] - y_arr[i0])
    d_proj = float(np.cos(yaw0) * dx + np.sin(yaw0) * dy)
    d_euclid = float(np.hypot(dx, dy))
    d_stop = max(0.0, d_proj)

    return {
        "u_cmd": float(u_cmd),
        "v_ss": v_ss,
        "t50": t50,
        "t10": t10,
        "d_stop": d_stop,
        "d_stop_euclid": d_euclid,
    }


def _sim_e6_pulse_task(args: tuple[str, float, float, float, float, float, int]) -> dict[str, Any]:
    plant_cfg, base_u, duty, period_T, t0, seconds, lp_w = args
    plant = _get_plant(plant_cfg)
    plant.reset()
    n_steps = int(round(seconds / plant.dt))
    t_arr = np.empty(n_steps, dtype=np.float64)
    vx_arr = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        t_now = k * plant.dt
        if t_now < t0:
            u = base_u
        else:
            ph = (t_now - t0) % period_T
            u = base_u if ph < duty * period_T else 0.0
        r = plant.step_control(u, 0.0, 0.0)
        t_arr[k] = r["t"]
        vx_arr[k] = r["vx_b"]
    vx_lp = _lp(vx_arr, lp_w)
    v_bar = float(np.mean(vx_lp[(t_arr >= 6.0) & (t_arr < seconds - 0.5)]))
    return {"duty": float(duty), "T": float(period_T), "v_bar": v_bar}


# ------------------------------------------------------------------ Bisection helper

def _bisect_gate(
    pool: ProcessPoolExecutor,
    plant_cfg: str,
    axis: str,
    sign: int,
    coarse_grid: list[float],
    seconds: float,
    win: tuple[float, float],
    lp_w: int,
    thr: float,
    res: float,
) -> tuple[float, float, dict[float, dict[str, Any]]]:
    """Coarse parallel scan + sequential bisection to `res` precision for one axis/sign."""
    tasks = []
    for u in coarse_grid:
        cmd = [0.0, 0.0, 0.0]
        idx = {"vx": 0, "vy": 1, "wz": 2}[axis]
        cmd[idx] = sign * u
        tasks.append((plant_cfg, cmd[0], cmd[1], cmd[2], seconds, win, lp_w))

    results = list(pool.map(_sim_const_task, tasks))
    cache: dict[float, dict[str, Any]] = {}
    metric_key = {"vx": "vx_mean", "vy": "vy_mean", "wz": "wz_mean"}[axis]

    lo = 0.0
    hi = None
    for u, r in zip(coarse_grid, results):
        cache[round(u, 6)] = r
        val = abs(r[metric_key])
        if val > thr and hi is None:
            hi = u
            break
        lo = u
    if hi is None:
        raise RuntimeError(f"Gate not triggered on {axis} sign={sign} up to {coarse_grid[-1]}")

    while (hi - lo) > res + 1e-9:
        mid = round(0.5 * (lo + hi), 4)
        if round(mid, 6) in cache:
            r = cache[round(mid, 6)]
        else:
            cmd = [0.0, 0.0, 0.0]
            cmd[{"vx": 0, "vy": 1, "wz": 2}[axis]] = sign * mid
            r = pool.submit(
                _sim_const_task, (plant_cfg, cmd[0], cmd[1], cmd[2], seconds, win, lp_w)
            ).result()
            cache[round(mid, 6)] = r
        if abs(r[metric_key]) > thr:
            hi = mid
        else:
            lo = mid

    # Ensure exact endpoints are in cache
    for ep in (lo, hi):
        key = round(ep, 6)
        if key not in cache:
            cmd = [0.0, 0.0, 0.0]
            cmd[{"vx": 0, "vy": 1, "wz": 2}[axis]] = sign * ep
            cache[key] = pool.submit(
                _sim_const_task, (plant_cfg, cmd[0], cmd[1], cmd[2], seconds, win, lp_w)
            ).result()

    return round(lo, 4), round(hi, 4), cache


def run_identification(
    plant_cfg_path: Path,
    exp_cfg_path: Path,
    out_dir: Path,
    model_json_path: Path,
    max_workers: int = 12,
) -> dict[str, Any]:
    t_start = time.time()
    plant_cfg_str = str(plant_cfg_path.resolve())
    exp_cfg = yaml.safe_load(exp_cfg_path.read_text(encoding="utf-8"))
    plant_cfg = yaml.safe_load(plant_cfg_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    model_json_path.parent.mkdir(parents=True, exist_ok=True)

    e1c = exp_cfg["E1"]
    e2c = exp_cfg["E2"]
    e2bc = exp_cfg["E2b"]
    e3c = exp_cfg["E3"]
    e4c = exp_cfg["E4"]
    e5c = exp_cfg["E5"]
    e6c = exp_cfg["E6"]

    lp_w = int(e1c["lp_steps"])
    e1_win = tuple(float(x) for x in e1c["steady_window"])
    e1_sec = float(e1c["run_seconds"])

    with ProcessPoolExecutor(
        max_workers=max_workers, initializer=_init_worker, initargs=(plant_cfg_str,)
    ) as pool:
        # -------------------------------------------------- E1 / E1L
        print("[E1/E1L] Running stand baseline and asymmetric forward/backward gates...", flush=True)
        stand_win = tuple(float(x) for x in e1c["stand_window"])
        stand_tasks = [
            (plant_cfg_str, 0.0, 0.0, 0.0, float(e1c["stand_seconds"]), stand_win, lp_w)
            for _ in range(int(e1c["stand_repeats"]))
        ]
        stand_res = list(pool.map(_sim_const_task, stand_tasks))
        stand_vs = [r["vx_mean"] for r in stand_res]
        v0 = float(np.mean(stand_vs))
        s0 = float(np.std(stand_vs, ddof=1)) if len(stand_vs) > 1 else 0.0
        thr = max(float(e1c["thr_sigma_mult"]) * s0, float(e1c["thr_min"]))

        coarse = [round(x, 4) for x in np.arange(float(e1c["coarse_step"]), float(e1c["coarse_max"]) + 1e-9, float(e1c["coarse_step"]))]
        u_off_plus, u_on_plus, cache_p = _bisect_gate(
            pool, plant_cfg_str, "vx", 1, coarse, e1_sec, e1_win, lp_w, thr, float(e1c["bisect_res"])
        )
        u_off_minus, u_on_minus, cache_n = _bisect_gate(
            pool, plant_cfg_str, "vx", -1, coarse, e1_sec, e1_win, lp_w, thr, float(e1c["bisect_res"])
        )

        # Paired gate [u_off, u_on] using |(v+ - v-)/2| > thr
        lo_pair, hi_pair = 0.0, min(u_on_plus, u_on_minus)
        while (hi_pair - lo_pair) > float(e1c["bisect_res"]) + 1e-9:
            mid = round(0.5 * (lo_pair + hi_pair), 4)
            rp_f = pool.submit(_sim_const_task, (plant_cfg_str, mid, 0.0, 0.0, e1_sec, e1_win, lp_w))
            rn_f = pool.submit(_sim_const_task, (plant_cfg_str, -mid, 0.0, 0.0, e1_sec, e1_win, lp_w))
            rp, rn = rp_f.result(), rn_f.result()
            cache_p[round(mid, 6)] = rp
            cache_n[round(mid, 6)] = rn
            v_pair = 0.5 * (rp["vx_mean"] - rn["vx_mean"])
            if abs(v_pair) > thr:
                hi_pair = mid
            else:
                lo_pair = mid
        u_off, u_on = round(lo_pair, 4), round(hi_pair, 4)

        # Dense forward & backward sweeps
        fwd_grid = sorted(
            {
                round(float(u), 4)
                for u in (
                    [u_on_plus, round(u_on_plus + 0.01, 3)]
                    + list(e1c["fwd_points"])
                )
                if u >= u_on_plus - 1e-9
            }
        )
        bwd_grid = sorted(
            {
                round(float(u), 4)
                for u in ([u_on_minus] + list(e1c["bwd_points"]))
                if u >= u_on_minus - 1e-9
            }
        )

        fwd_todo = [u for u in fwd_grid if round(u, 6) not in cache_p]
        bwd_todo = [u for u in bwd_grid if round(u, 6) not in cache_n]

        f_futs = {u: pool.submit(_sim_const_task, (plant_cfg_str, u, 0.0, 0.0, e1_sec, e1_win, lp_w)) for u in fwd_todo}
        b_futs = {u: pool.submit(_sim_const_task, (plant_cfg_str, -u, 0.0, 0.0, e1_sec, e1_win, lp_w)) for u in bwd_todo}
        rise_fut = pool.submit(
            _sim_step_rise_task,
            (
                plant_cfg_str,
                0.0,
                float(e1c["rise_target"]),
                float(e1c["rise_t_step"]),
                float(e1c["rise_seconds"]),
                int(e1c["rise_lp_steps"]),
            ),
        )
        for u, fut in f_futs.items():
            cache_p[round(u, 6)] = fut.result()
        for u, fut in b_futs.items():
            cache_n[round(u, 6)] = fut.result()

        rise_raw = rise_fut.result()
        t_r, v_r, t_sr = rise_raw["t"], rise_raw["vx_lp"], float(rise_raw["t_step"])
        v_r_base = float(np.mean(v_r[(t_r >= 1.0) & (t_r < t_sr - 0.1)]))
        v_r_top = float(np.mean(v_r[(t_r >= float(e1c["rise_seconds"]) - 1.5) & (t_r < float(e1c["rise_seconds"]) - 0.2)]))
        m_r = (t_r >= t_sr) & (t_r < float(e1c["rise_seconds"]))
        tt_r, ss_r = t_r[m_r], v_r[m_r]
        t10_e1 = float(tt_r[np.argmax(ss_r >= v_r_base + 0.10 * (v_r_top - v_r_base))] - t_sr)
        t90_e1 = float(tt_r[np.argmax(ss_r >= v_r_base + 0.90 * (v_r_top - v_r_base))] - t_sr)

        # Estimate gait_hz from steady forward walking (u=0.35 or 0.30)
        gait_candidates = [cache_p[k]["gait_hz"] for k in sorted(cache_p) if k >= max(0.25, u_on_plus + 0.05) and cache_p[k]["gait_hz"] > 0.5]
        gait_hz = float(np.median(gait_candidates)) if gait_candidates else float(e2c["gait_hz_default"])

        # Fit K_plus / R2_plus & K_minus / R2_minus
        fwd_lin_min = max(float(e1c["fwd_lin_floor"]), u_on_plus + float(e1c["fwd_lin_margin"]))
        xf = np.array([u for u in fwd_grid if u >= fwd_lin_min - 1e-9], dtype=np.float64)
        yf = np.array([cache_p[round(u, 6)]["vx_mean"] for u in xf], dtype=np.float64)
        K_plus_0, K_plus_slope, b_plus, R2_plus = _fit_line(xf, yf)

        bwd_lin_min = max(float(e1c["bwd_lin_floor"]), u_on_minus + float(e1c["bwd_lin_margin"]))
        xb = np.array([u for u in bwd_grid if u >= bwd_lin_min - 1e-9], dtype=np.float64)
        yb = np.array([abs(cache_n[round(u, 6)]["vx_mean"]) for u in xb], dtype=np.float64)
        K_minus_0, K_minus_slope, b_minus, R2_minus = _fit_line(xb, yb)

        # Paired K / b / R2 over common linear range
        common_u = sorted(set(fwd_grid) & set(bwd_grid))
        xp_u = np.array([u for u in common_u if u >= fwd_lin_min - 1e-9], dtype=np.float64)
        yp_v = np.array(
            [0.5 * (cache_p[round(u, 6)]["vx_mean"] - cache_n[round(u, 6)]["vx_mean"]) for u in xp_u],
            dtype=np.float64,
        )
        K_pair_0, K_pair_slope, b_pair, R2_pair = _fit_line(xp_u, yp_v)

        u_plus_tab, v_plus_tab = _make_strictly_monotone(
            fwd_grid, [cache_p[round(u, 6)]["vx_mean"] for u in fwd_grid]
        )
        u_minus_tab, v_minus_tab = _make_strictly_monotone(
            bwd_grid, [abs(cache_n[round(u, 6)]["vx_mean"]) for u in bwd_grid]
        )

        # -------------------------------------------------- E2, E2b, E3, E4, E5, E6 in parallel!
        print(
            f"[E1] u_off+/u_on+ = {u_off_plus:.3f}/{u_on_plus:.3f}, "
            f"u_off-/u_on- = {u_off_minus:.3f}/{u_on_minus:.3f}, gait_hz={gait_hz:.3f} Hz",
            flush=True,
        )
        print("[E2..E6] Dispatching parallel simulation suite...", flush=True)

        # E2 jobs
        e2_base = round(max(float(e2c["base_floor"]), u_on_plus + float(e2c["base_margin"])), 3)
        e2_target = float(e2c["target"])
        e2_n_ph = int(e2c["phases"])
        tg = 1.0 / max(gait_hz, 0.5)
        e2_phis = [round(k * tg / e2_n_ph, 4) for k in range(e2_n_ph)]
        e2_futs = [
            pool.submit(
                _sim_step_rise_task,
                (plant_cfg_str, e2_base, e2_target, float(e2c["t_step_base"]) + phi, float(e2c["seconds"]), 1),
            )
            for phi in e2_phis
        ]

        # E2b PRBS job
        u0_prbs = round(max(float(e2bc["u0_floor"]), u_on_plus + float(e2bc["u0_margin"])), 3)
        e2b_fut = pool.submit(
            _sim_prbs_task,
            (
                plant_cfg_str,
                u0_prbs,
                float(e2bc["amp"]),
                float(e2bc["tb"]),
                int(e2bc["order"]),
                int(e2bc["repeats"]),
                int(e2bc["seed"]),
                float(e2bc["settle"]),
            ),
        )

        # E3 jobs (walking carriers + inplace lateral)
        e3_carriers = sorted(
            {
                round(max(float(e3c["carrier_floor"]), u_on_plus + float(e3c["carrier_margin"])), 3)
                if idx == 0
                else round(float(c), 3)
                for idx, c in enumerate(e3c["carriers"])
            }
        )
        e3_uys = [float(u) for u in e3c["uys"]]
        e3_win = tuple(float(x) for x in e3c["steady_window"])
        e3_futs = {
            (c, uy, sg): pool.submit(
                _sim_const_task,
                (plant_cfg_str, c, sg * uy, 0.0, float(e3c["seconds"]), e3_win, lp_w),
            )
            for c in e3_carriers
            for uy in e3_uys
            for sg in (1, -1)
        }
        e3_inplace_futs = {
            uy: pool.submit(
                _sim_const_task,
                (plant_cfg_str, 0.0, uy, 0.0, float(e3c["inplace_seconds"]), e3_win, lp_w),
            )
            for uy in e3c["inplace_uys"]
        }

        # E4 jobs (walking yaw + pure inplace yaw)
        e4_futs = {
            (c, amp, sg): pool.submit(
                _sim_e4_walk_task,
                (plant_cfg_str, float(c), float(amp), sg, float(e4c["seconds"])),
            )
            for c in e4c["carriers"]
            for amp in e4c["amps"]
            for sg in (1, -1)
        }
        e4_in_win = tuple(float(x) for x in e4c["inplace_steady_window"])
        e4_in_futs = {
            (w, sg): pool.submit(
                _sim_const_task,
                (plant_cfg_str, 0.0, 0.0, sg * float(w), float(e4c["inplace_seconds"]), e4_in_win, lp_w),
            )
            for w in e4c["inplace_ws"]
            for sg in (1, -1)
        }

        # E5 norm gating check below u_on_plus
        e5_win = tuple(float(x) for x in e5c["steady_window"])
        e5_carriers = sorted(
            {
                round(u, 4)
                for u in (
                    0.0,
                    round(0.5 * u_off_plus, 3),
                    round(max(0.01, u_off_plus - 0.03), 3),
                    round(max(0.01, u_off_plus - 0.01), 3),
                    round(u_on_plus + 0.03, 3),
                )
            }
        )
        e5_futs = {}
        for c in e5_carriers:
            e5_futs[(c, "vy")] = pool.submit(
                _sim_const_task,
                (plant_cfg_str, c, float(e5c["stim_vy"]), 0.0, float(e5c["seconds"]), e5_win, lp_w),
            )
            e5_futs[(c, "yaw")] = pool.submit(
                _sim_const_task,
                (plant_cfg_str, c, 0.0, float(e5c["stim_yaw"]), float(e5c["seconds"]), e5_win, lp_w),
            )

        # E6 jobs (stops + pulses)
        e6_stops = [float(u) for u in e6c["stops"]]
        e6_stop_futs = {
            u: pool.submit(
                _sim_e6_stop_task,
                (plant_cfg_str, u, float(e6c["stop_t0"]), float(e6c["stop_seconds"]), lp_w),
            )
            for u in e6_stops
        }
        e6_pulse_base = round(max(float(e6c["pulse_base_floor"]), u_on_plus + 0.07), 3)
        e6_pulse_futs = {
            duty: pool.submit(
                _sim_e6_pulse_task,
                (
                    plant_cfg_str,
                    e6_pulse_base,
                    float(duty),
                    round(tg, 4),
                    float(e6c["pulse_t0"]),
                    float(e6c["pulse_seconds"]),
                    lp_w,
                ),
            )
            for duty in e6c["pulse_duties"]
        }

        # Collect E2
        dt = 0.02
        grid = np.arange(-0.30, 1.501, dt)
        stack, ss_list, gph_list = [], [], []
        for phi, fut in zip(e2_phis, e2_futs):
            res = fut.result()
            t_e2 = res["t"]
            ts = t_e2 - (float(e2c["t_step_base"]) + phi)
            k0 = int(np.argmin(np.abs(t_e2 - (float(e2c["t_step_base"]) + phi))))
            gph_list.append(float(res["g0"][k0]))
            m = (ts >= grid[0]) & (ts <= grid[-1])
            y_interp = np.interp(grid, ts[m], res["vx_b"][m])
            stack.append(y_interp)
            ss_list.append(float(np.mean(y_interp[grid > 0.8])))

        stack_arr = np.asarray(stack, dtype=np.float64)
        avg_curve = np.mean(stack_arr, axis=0)
        v0_e2 = float(np.mean(avg_curve[grid < 0.0]))
        vss_e2 = float(np.mean(avg_curve[grid > 0.8]))
        y_norm = (avg_curve - v0_e2) / max(vss_e2 - v0_e2, 1e-6)

        def _cross_e2(th: float) -> float | None:
            hit = np.where((grid > 0.0) & (y_norm >= th))[0]
            return float(grid[hit[0]]) if len(hit) else None

        t10_e2, t50_e2, t90_e2 = _cross_e2(0.10), _cross_e2(0.50), _cross_e2(0.90)
        tau_rise_e2 = (t90_e2 - t50_e2) / float(np.log(5.0)) if (t50_e2 is not None and t90_e2 is not None) else None
        delay_e2 = (t50_e2 - tau_rise_e2 * float(np.log(2.0))) if (t50_e2 is not None and tau_rise_e2 is not None) else None

        best_e2 = None
        m2 = (grid >= 0.0) & (grid <= 1.4)
        for td_g in np.arange(0.0, 0.40, 0.005):
            for tau_g in np.arange(0.02, 0.60, 0.005):
                pred = np.where(grid > td_g, 1.0 - np.exp(-(grid - td_g) / tau_g), 0.0)
                err = float(np.sum((pred[m2] - y_norm[m2]) ** 2))
                if best_e2 is None or err < best_e2[0]:
                    best_e2 = (err, float(td_g), float(tau_g))
        assert best_e2 is not None
        ls_rmse = float(np.sqrt(best_e2[0] / max(int(np.sum(m2)), 1)))
        ls_delay, ls_tau = best_e2[1], best_e2[2]
        sv_e2 = np.asarray(ss_list, dtype=np.float64)
        disp_pct = float(np.std(sv_e2, ddof=1) / max(abs(float(np.mean(sv_e2))), 1e-6) * 100.0)

        # Collect E2b PRBS
        prbs_res = e2b_fut.result()
        t_p, u_p, y_p = prbs_res["t"], prbs_res["cmd_x"], prbs_res["vx_b"]
        m_p = t_p > float(e2bc["settle"]) + 0.5
        f_w, Suu, Suy, Syy = _welch(u_p[m_p], y_p[m_p], prbs_res["dt"], float(e2bc["seg_s"]))
        H = Suy / np.maximum(Suu, 1e-30)
        coh = np.abs(Suy) ** 2 / np.maximum(Suu * Syy, 1e-30)
        keep = np.ones_like(f_w, dtype=bool)
        notch = float(e2bc["gait_notch_hz"])
        for h in range(1, 6):
            keep &= np.abs(f_w - h * gait_hz) > notch
        coh_min = float(e2bc["coh_min"])
        band = (f_w >= 0.15) & (f_w <= 12.0) & keep & (coh > coh_min)
        if np.sum(band) < 4:
            band = (f_w >= 0.15) & (f_w <= 8.0) & keep & (coh > 0.35)
        fb, Hb, cb = f_w[band], H[band], coh[band]
        best_prbs = None
        for tau_g in np.arange(0.02, 1.0, 0.005):
            for td_g in np.arange(0.0, 0.6, 0.005):
                base_tf = np.exp(-1j * 2.0 * np.pi * fb * td_g) / (1.0 + 1j * 2.0 * np.pi * fb * tau_g)
                K_g = float(np.real(np.vdot(base_tf, Hb) / max(np.vdot(base_tf, base_tf), 1e-12)))
                err = float(np.sum(np.abs(Hb - K_g * base_tf) ** 2))
                if best_prbs is None or err < best_prbs[0]:
                    best_prbs = (err, float(tau_g), float(td_g), K_g)
        assert best_prbs is not None
        e0_p, tau_prbs, td_prbs, K_prbs = best_prbs

        def _err_prbs(tau_v: float) -> float:
            base_tf = np.exp(-1j * 2.0 * np.pi * fb * td_prbs) / (1.0 + 1j * 2.0 * np.pi * fb * tau_v)
            K_g = float(np.real(np.vdot(base_tf, Hb) / max(np.vdot(base_tf, base_tf), 1e-12)))
            return float(np.sum(np.abs(Hb - K_g * base_tf) ** 2))

        s2_p = e0_p / max(len(fb) - 3, 1)
        tau_lo = tau_hi = tau_prbs
        for dth in np.arange(0.005, 0.5, 0.005):
            if _err_prbs(max(0.005, tau_prbs - dth)) > e0_p + 3.84 * s2_p:
                tau_lo = max(0.005, tau_prbs - dth)
                break
        for dth in np.arange(0.005, 0.5, 0.005):
            if _err_prbs(tau_prbs + dth) > e0_p + 3.84 * s2_p:
                tau_hi = tau_prbs + dth
                break

        # Collect E3
        per_carrier: dict[str, dict[str, Any]] = {}
        for c in e3_carriers:
            xs_p, ys_p, xs_n, ys_n, xs_pair, ys_pair, drifts = [], [], [], [], [], [], []
            for uy in e3_uys:
                rp = e3_futs[(c, uy, 1)].result()
                rn = e3_futs[(c, uy, -1)].result()
                xs_p.append(uy)
                ys_p.append(rp["vy_mean"])
                xs_n.append(uy)
                ys_n.append(abs(rn["vy_mean"]))
                xs_pair.append(uy)
                ys_pair.append(0.5 * (rp["vy_mean"] - rn["vy_mean"]))
                drifts.append(0.5 * (rp["vy_mean"] + rn["vy_mean"]))
            xp, yp = np.asarray(xs_p), np.asarray(ys_p)
            xn, yn = np.asarray(xs_n), np.asarray(ys_n)
            xpr, ypr = np.asarray(xs_pair), np.asarray(ys_pair)
            Kp = float((xp @ yp) / (xp @ xp))
            Kn = float((xn @ yn) / (xn @ xn))
            Kpr = float((xpr @ ypr) / (xpr @ xpr))
            r2p = float(1.0 - np.sum((yp - Kp * xp) ** 2) / max(np.sum((yp - np.mean(yp)) ** 2), 1e-12))
            r2n = float(1.0 - np.sum((yn - Kn * xn) ** 2) / max(np.sum((yn - np.mean(yn)) ** 2), 1e-12))
            r2pr = float(1.0 - np.sum((ypr - Kpr * xpr) ** 2) / max(np.sum((ypr - np.mean(ypr)) ** 2), 1e-12))
            per_carrier[str(c)] = {
                "Ky": Kpr,
                "r2": r2pr,
                "Ky_plus": Kp,
                "r2_plus": r2p,
                "Ky_minus": Kn,
                "r2_minus": r2n,
                "drift": float(np.mean(drifts)),
                "drift_std": float(np.std(drifts, ddof=1)) if len(drifts) > 1 else 0.0,
            }
        K_vy = float(np.mean([v["Ky"] for v in per_carrier.values()]))
        K_vy_plus = float(np.mean([v["Ky_plus"] for v in per_carrier.values()]))
        K_vy_minus = float(np.mean([v["Ky_minus"] for v in per_carrier.values()]))
        K_vy_plus_std = float(np.std([v["Ky_plus"] for v in per_carrier.values()], ddof=1))
        b_vy = float(np.mean([v["drift"] for v in per_carrier.values()]))
        b_vy_std = float(np.std([v["drift"] for v in per_carrier.values()], ddof=1))

        # E3 in-place lateral gate (scan + bisection between bracket)
        inplace_vy_res = {uy: e3_inplace_futs[uy].result() for uy in e3c["inplace_uys"]}
        vy_off_in = 0.0
        vy_on_in = float(e3c["inplace_uys"][-1])
        for uy in sorted(inplace_vy_res):
            r = inplace_vy_res[uy]
            if abs(r["vy_mean"]) > max(0.02, thr) and r["gait_active"] > 0.1:
                vy_on_in = float(uy)
                break
            vy_off_in = float(uy)
        # Refine vy_on_inplace via 0.001 m/s bisection
        lo_vy, hi_vy = vy_off_in, vy_on_in
        while (hi_vy - lo_vy) > 0.0015:
            mid = round(0.5 * (lo_vy + hi_vy), 4)
            rm = pool.submit(_sim_const_task, (plant_cfg_str, 0.0, mid, 0.0, float(e3c["inplace_seconds"]), e3_win, lp_w)).result()
            if abs(rm["vy_mean"]) > max(0.02, thr) and rm["gait_active"] > 0.1:
                hi_vy = mid
            else:
                lo_vy = mid
        vy_off_inplace, vy_on_inplace = round(lo_vy, 4), round(hi_vy, 4)

        # Collect E4 walking yaw
        e4_rows, taus_psi = [], []
        for (c, amp, sg), fut in sorted(e4_futs.items()):
            res = fut.result()
            t4, w4, cmd4 = res["t"], res["yaw_rate"], res["cmd_psi"]
            wf = _seg(t4, w4, 6.5, 7.8)[0]
            wb = _seg(t4, w4, 15.0, 16.8)[0]
            cf = _seg(t4, cmd4, 6.5, 7.8)[0]
            cb = _seg(t4, cmd4, 15.0, 16.8)[0]
            drift4 = _seg(t4, w4, 9.0, 11.5)[0]
            e4_rows.append(
                {
                    "carrier": c,
                    "amp": amp,
                    "sign": sg,
                    "cmd_f": cf,
                    "w_f": wf,
                    "cmd_b": cb,
                    "w_b": wb,
                    "drift": drift4,
                }
            )
            ss4 = abs(wf)
            m4 = (t4 >= 4.0) & (t4 < 8.0)
            # handle positive or negative sg
            hit4 = np.where(m4 & ((w4 * np.sign(wf)) >= 0.632 * ss4))[0]
            if ss4 > 0.05 and len(hit4):
                taus_psi.append(float(t4[hit4[0]] - 4.0))

        cf_arr = np.array([r["cmd_f"] for r in e4_rows], dtype=np.float64)
        wf_arr = np.array([r["w_f"] for r in e4_rows], dtype=np.float64)
        cb_arr = np.array([r["cmd_b"] for r in e4_rows], dtype=np.float64)
        wb_arr = np.array([r["w_b"] for r in e4_rows], dtype=np.float64)
        # Positive & negative gains by signed direction
        all_cmd = np.concatenate([cf_arr, cb_arr])
        all_w = np.concatenate([wf_arr, wb_arr])
        pos_mask = all_cmd > 0
        neg_mask = all_cmd < 0
        Kp_yaw = float(np.mean(all_w[pos_mask] / all_cmd[pos_mask]))
        Kn_yaw = float(np.mean(all_w[neg_mask] / all_cmd[neg_mask]))
        K_omega = float((all_cmd @ all_w) / (all_cmd @ all_cmd))
        R2_yaw = float(1.0 - np.sum((all_w - K_omega * all_cmd) ** 2) / max(np.sum((all_w - np.mean(all_w)) ** 2), 1e-12))
        tau_psi = float(np.median(taus_psi)) if taus_psi else 0.05
        drift_zero = float(np.mean([r["drift"] for r in e4_rows]))

        # Collect E4 pure in-place yaw scan + 0.001 bisection
        e4_in_cache: dict[tuple[float, int], dict[str, Any]] = {
            (float(w), sg): fut.result() for (w, sg), fut in e4_in_futs.items()
        }
        w_off_in, w_on_in = 0.0, float(e4c["inplace_ws"][-1])
        for w in sorted(float(x) for x in e4c["inplace_ws"]):
            rp = e4_in_cache[(w, 1)]
            rn = e4_in_cache[(w, -1)]
            r_pair = 0.5 * (rp["wz_mean"] - rn["wz_mean"])
            if abs(r_pair) > 0.06 and (rp["gait_active"] > 0.1 or rn["gait_active"] > 0.1):
                w_on_in = w
                break
            w_off_in = w
        lo_w, hi_w = w_off_in, w_on_in
        while (hi_w - lo_w) > 0.0015:
            mid = round(0.5 * (lo_w + hi_w), 4)
            rp_f = pool.submit(_sim_const_task, (plant_cfg_str, 0.0, 0.0, mid, float(e4c["inplace_seconds"]), e4_in_win, lp_w))
            rn_f = pool.submit(_sim_const_task, (plant_cfg_str, 0.0, 0.0, -mid, float(e4c["inplace_seconds"]), e4_in_win, lp_w))
            rp, rn = rp_f.result(), rn_f.result()
            e4_in_cache[(mid, 1)] = rp
            e4_in_cache[(mid, -1)] = rn
            r_pair = 0.5 * (rp["wz_mean"] - rn["wz_mean"])
            if abs(r_pair) > 0.06 and (rp["gait_active"] > 0.1 or rn["gait_active"] > 0.1):
                hi_w = mid
            else:
                lo_w = mid
        w_off_inplace, w_on_inplace = round(lo_w, 4), round(hi_w, 4)

        w_tab_raw, r_tab_raw = [], []
        for w in sorted({w_on_inplace} | {float(x) for x in e4c["inplace_ws"] if float(x) >= w_on_inplace - 1e-9}):
            if (w, 1) not in e4_in_cache:
                e4_in_cache[(w, 1)] = pool.submit(
                    _sim_const_task, (plant_cfg_str, 0.0, 0.0, w, float(e4c["inplace_seconds"]), e4_in_win, lp_w)
                ).result()
            if (w, -1) not in e4_in_cache:
                e4_in_cache[(w, -1)] = pool.submit(
                    _sim_const_task, (plant_cfg_str, 0.0, 0.0, -w, float(e4c["inplace_seconds"]), e4_in_win, lp_w)
                ).result()
            r_pair = 0.5 * (e4_in_cache[(w, 1)]["wz_mean"] - e4_in_cache[(w, -1)]["wz_mean"])
            w_tab_raw.append(w)
            r_tab_raw.append(abs(r_pair))
        w_inplace_tab, r_inplace_tab = _make_strictly_monotone(w_tab_raw, r_tab_raw)

        # Collect E5 norm gating
        e5_summary: dict[str, dict[str, Any]] = {"vy": {}, "yaw": {}}
        for (c, ax), fut in sorted(e5_futs.items()):
            r = fut.result()
            resp = r["vy_mean"] if ax == "vy" else r["wz_mean"]
            e5_summary[ax][f"{c:.4f}"] = {
                "carrier": c,
                "resp": float(resp),
                "gait_active": float(r["gait_active"]),
                "cmd_norm": float(np.hypot(c, float(e5c["stim_vy"]) if ax == "vy" else float(e5c["stim_yaw"]))),
            }
        # Below-gate max gait activity
        below_gate_active = [
            v["gait_active"]
            for ax_dict in e5_summary.values()
            for v in ax_dict.values()
            if v["cmd_norm"] < u_off_plus - 1e-4
        ]
        e5_sub_gate_inactive = all(g < 0.05 for g in below_gate_active) if below_gate_active else True

        # Collect E6 stops and pulses
        stops = [e6_stop_futs[u].result() for u in e6_stops]
        stop_v_raw = [0.0] + [float(s["v_ss"]) for s in stops]
        stop_d_raw = [0.015] + [float(s["d_stop"]) for s in stops]
        stop_v_tab, stop_d_tab = _make_strictly_monotone(stop_v_raw, stop_d_raw, min_step=0.001)
        # Ensure exact (0.0, 0.015) at start
        stop_v_tab[0] = 0.0
        stop_d_tab[0] = 0.015
        for i in range(1, len(stop_d_tab)):
            if stop_d_tab[i] <= stop_d_tab[i - 1]:
                stop_d_tab[i] = round(stop_d_tab[i - 1] + 0.001, 6)

        pulses_raw = [e6_pulse_futs[d].result() for d in e6c["pulse_duties"]]
        v_ref_pulse = next((p["v_bar"] for p in pulses_raw if abs(p["duty"] - 1.0) < 1e-6), pulses_raw[-1]["v_bar"])
        pulses = [
            {
                "duty": p["duty"],
                "T": p["T"],
                "v_bar": p["v_bar"],
                "ratio": float(p["v_bar"] / max(v_ref_pulse, 1e-6)),
            }
            for p in pulses_raw
        ]

    # -------------------------------------------------- Assemble fit_se2.json
    fit_se2 = {
        "E1": {
            "K": K_pair_0,
            "K_slope": K_pair_slope,
            "K_plus": K_plus_0,
            "K_plus_slope": K_plus_slope,
            "K_minus": K_minus_0,
            "K_minus_slope": K_minus_slope,
            "b": b_pair,
            "b_plus": b_plus,
            "b_minus": b_minus,
            "R2": R2_pair,
            "R2_plus": R2_plus,
            "R2_minus": R2_minus,
            "u_plus": u_plus_tab,
            "v_plus": v_plus_tab,
            "u_minus": u_minus_tab,
            "v_minus": v_minus_tab,
        },
        "E1L": {
            "gate": {
                "u_off": u_off,
                "u_on": u_on,
                "u_off_plus": u_off_plus,
                "u_on_plus": u_on_plus,
                "u_off_minus": u_off_minus,
                "u_on_minus": u_on_minus,
                "threshold": thr,
                "stand": {"v": v0, "std": s0, "n": len(stand_vs)},
            },
            "jump": {
                "v_on_plus": float(cache_p[round(u_on_plus, 6)]["vx_mean"]),
                "v_on_minus": float(cache_n[round(u_on_minus, 6)]["vx_mean"]),
            },
            "stand": {"v": v0, "std": s0, "n": len(stand_vs)},
            "rise": {"t10": t10_e1, "t90": t90_e1, "v_base": v_r_base, "v_top": v_r_top},
        },
        "E2": {
            "tau": ls_tau,
            "tau_ls": ls_tau,
            "tau_rise": tau_rise_e2,
            "ls_delay": ls_delay,
            "ls_rmse": ls_rmse,
            "t10": t10_e2,
            "t50": t50_e2,
            "t90": t90_e2,
            "td": delay_e2,
            "v0": v0_e2,
            "v_ss": vss_e2,
            "disp_pct": disp_pct,
            "gait_hz": gait_hz,
            "base": e2_base,
            "target": e2_target,
        },
        "E2b": {
            "K": K_prbs,
            "tau": tau_prbs,
            "tau_ci": [float(tau_lo), float(tau_hi)],
            "td": td_prbs,
            "coh_median": float(np.median(np.abs(cb))),
            "n_bands": int(len(fb)),
            "u0": u0_prbs,
            "amp": float(e2bc["amp"]),
        },
        "E3": {
            "K_vy": K_vy,
            "K_vy_plus": K_vy_plus,
            "K_vy_minus": K_vy_minus,
            "K_vy_plus_std": K_vy_plus_std,
            "b_vy": b_vy,
            "b_vy_std": b_vy_std,
            "per_carrier": per_carrier,
            "vy_off_inplace": vy_off_inplace,
            "vy_on_inplace": vy_on_inplace,
        },
        "E4": {
            "K_omega": K_omega,
            "tau_psi": tau_psi,
            "K_plus": Kp_yaw,
            "K_minus": Kn_yaw,
            "asym": float((Kn_yaw - Kp_yaw) / max(abs(Kp_yaw), 1e-9)),
            "R2": R2_yaw,
            "drift": drift_zero,
            "w_off_inplace": w_off_inplace,
            "w_on_inplace": w_on_inplace,
            "w_inplace": w_inplace_tab,
            "r_inplace": r_inplace_tab,
        },
        "E5": {
            "sub_gate_inactive": e5_sub_gate_inactive,
            "by_axis": e5_summary,
        },
        "E6": {
            "stops": stops,
            "pulses": pulses,
            "stop_v": stop_v_tab,
            "stop_d": stop_d_tab,
        },
        "sources": ["E1_adaptive", "E2", "E2b", "E3", "E4_yaw", "E5_gating", "E6"],
    }
    (out_dir / "fit_se2.json").write_text(json.dumps(fit_se2, indent=2) + "\n", encoding="utf-8")

    # -------------------------------------------------- Assemble rpo_se2_model.json
    clip_cmd = plant_cfg["policy"]["clip_cmd"]
    rpo_model = {
        "schema": "rpo_se2_kinematic_model_v1",
        "robot": "rpo",
        "policy": "policy.onnx",
        "dt": 0.02,
        "clip_cmd": {
            "vx": [float(clip_cmd[0]), float(clip_cmd[1])],
            "vy": [float(clip_cmd[2]), float(clip_cmd[3])],
            "wz": [float(clip_cmd[4]), float(clip_cmd[5])],
        },
        "gate": {
            "u_off_plus": u_off_plus,
            "u_on_plus": u_on_plus,
            "u_off_minus": u_off_minus,
            "u_on_minus": u_on_minus,
            "u_off": u_off,
            "u_on": u_on,
            "vy_off_inplace": vy_off_inplace,
            "vy_on_inplace": vy_on_inplace,
            "w_off_inplace": w_off_inplace,
            "w_on_inplace": w_on_inplace,
            "threshold": thr,
            "stand": {"v": v0, "std": s0, "n": len(stand_vs)},
            "sub_gate_inactive": e5_sub_gate_inactive,
        },
        "forward": {
            "u_plus": u_plus_tab,
            "v_plus": v_plus_tab,
            "u_minus": u_minus_tab,
            "v_minus": v_minus_tab,
            "K_plus": K_plus_0,
            "K_plus_slope": K_plus_slope,
            "R2_plus": R2_plus,
            "b_plus": b_plus,
            "K_minus": K_minus_0,
            "K_minus_slope": K_minus_slope,
            "R2_minus": R2_minus,
            "b_minus": b_minus,
            "K": K_pair_0,
            "R2": R2_pair,
            "b": b_pair,
            "jump": fit_se2["E1L"]["jump"],
        },
        "dynamics": {
            "tau_v": ls_tau,
            "tau_v_ls": ls_tau,
            "ls_delay": ls_delay,
            "ls_rmse": ls_rmse,
            "tau_v_rise": tau_rise_e2,
            "delay_s": delay_e2,
            "t10": t10_e2,
            "t50": t50_e2,
            "t90": t90_e2,
            "disp_pct": disp_pct,
            "gait_hz": gait_hz,
            "rise_step_035": fit_se2["E1L"]["rise"],
            "prbs": {
                "K_prbs": K_prbs,
                "tau_prbs": tau_prbs,
                "td_prbs": td_prbs,
                "tau_ci": [float(tau_lo), float(tau_hi)],
                "coh_median": float(np.median(np.abs(cb))),
                "n_bands": int(len(fb)),
            },
        },
        "lateral": {
            "K_vy": K_vy,
            "K_vy_plus": K_vy_plus,
            "K_vy_minus": K_vy_minus,
            "K_vy_plus_std": K_vy_plus_std,
            "b_vy": b_vy,
            "b_vy_std": b_vy_std,
            "vy_off_inplace": vy_off_inplace,
            "vy_on_inplace": vy_on_inplace,
            "per_carrier": per_carrier,
        },
        "yaw": {
            "K_omega": K_omega,
            "K_plus": Kp_yaw,
            "K_minus": Kn_yaw,
            "asym": fit_se2["E4"]["asym"],
            "R2": R2_yaw,
            "tau_psi": tau_psi,
            "drift_zero": drift_zero,
            "w_off_inplace": w_off_inplace,
            "w_on_inplace": w_on_inplace,
            "w_inplace": w_inplace_tab,
            "r_inplace": r_inplace_tab,
        },
        "terminal": {
            "stop_v": stop_v_tab,
            "stop_d": stop_d_tab,
            "stops": stops,
            "pulses": pulses,
        },
    }
    model_json_path.write_text(json.dumps(rpo_model, indent=2) + "\n", encoding="utf-8")

    # -------------------------------------------------- Audit (audit_rpo.json)
    checks: list[dict[str, Any]] = []

    def _chk(name: str, cond: bool, detail: str, level: str = "blocking") -> None:
        status = "pass" if cond else ("warn" if level == "warn" else "fail")
        checks.append({"check": name, "ok": bool(cond), "status": status, "detail": detail})

    _chk("sources_complete", len(fit_se2["sources"]) == 7, ", ".join(fit_se2["sources"]))
    _chk("e1_forward_linearity", R2_plus >= 0.990, f"R2_plus={R2_plus:.5f}, K_plus={K_plus_0:.4f}")
    _chk(
        "e1_forward_gate_width",
        abs(u_on_plus - u_off_plus) <= 0.0011,
        f"u_off+={u_off_plus:.4f}, u_on+={u_on_plus:.4f}",
    )
    _chk(
        "e1_backward_gate_width",
        abs(u_on_minus - u_off_minus) <= 0.0011,
        f"u_off-={u_off_minus:.4f}, u_on-={u_on_minus:.4f}",
    )
    _chk("stand_stationary", abs(v0) < 0.005, f"v0={v0*1000:+.2f} mm/s")
    _chk(
        "lookup_tables_monotone",
        bool(
            np.all(np.diff(u_plus_tab) > 0)
            and np.all(np.diff(v_plus_tab) > 0)
            and np.all(np.diff(u_minus_tab) > 0)
            and np.all(np.diff(v_minus_tab) > 0)
            and np.all(np.diff(w_inplace_tab) > 0)
            and np.all(np.diff(r_inplace_tab) > 0)
            and np.all(np.diff(stop_v_tab) > 0)
            and np.all(np.diff(stop_d_tab) > 0)
        ),
        "u_plus/v_plus, u_minus/v_minus, w_inplace/r_inplace, stop_v/stop_d strictly increasing",
    )
    tau_diff_rel = abs(ls_tau - tau_prbs) / max(ls_tau, 1e-6)
    _chk(
        "e2_e2b_tau_consistency",
        tau_diff_rel <= 0.35,
        f"tau_ls={ls_tau:.3f}s vs tau_prbs={tau_prbs:.3f}s (diff={tau_diff_rel*100:.1f}%)",
        level="warn",
    )
    _chk("e2_phase_dispersion", disp_pct < 5.0, f"disp_pct={disp_pct:.2f}%")
    min_e3_r2 = min(v["r2"] for v in per_carrier.values())
    _chk("e3_lateral_r2", min_e3_r2 >= 0.97, f"min_r2={min_e3_r2:.4f}, K_vy={K_vy:.4f}")
    _chk("e4_yaw_dynamics", tau_psi <= 0.35 and R2_yaw >= 0.98, f"K_omega={K_omega:.4f}, tau_psi={tau_psi:.3f}s, R2={R2_yaw:.4f}")
    _chk("e5_sub_gate_inactive", e5_sub_gate_inactive, f"sub_gate_inactive={e5_sub_gate_inactive}")
    _chk(
        "e6_stop_table_origin",
        stop_v_tab[0] == 0.0 and abs(stop_d_tab[0] - 0.015) < 1e-6,
        f"stop_v[0]={stop_v_tab[0]}, stop_d[0]={stop_d_tab[0]}",
    )

    n_warn = sum(1 for c in checks if c["status"] == "warn")
    n_blocking = sum(1 for c in checks if c["status"] in ("pass", "fail"))
    n_ok = sum(1 for c in checks if c["status"] == "pass")
    n_fail = sum(1 for c in checks if c["status"] == "fail")
    audit = {
        "schema": "audit_rpo_v1",
        "n_checks": len(checks),
        "n_blocking": n_blocking,
        "n_ok": n_ok,
        "n_warn": n_warn,
        "blocking_pass": (n_fail == 0),
        "checks": checks,
    }
    (out_dir / "audit_rpo.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    # -------------------------------------------------- Diagnostic figure (2x2 English ASCII)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.5), dpi=150)

    # (0,0) E1 Forward/Backward Map & Gates
    ax = axes[0, 0]
    u_all_p = np.array(sorted(cache_p.keys()))
    v_all_p = np.array([cache_p[u]["vx_mean"] for u in u_all_p])
    u_all_n = np.array(sorted(cache_n.keys()))
    v_all_n = np.array([cache_n[u]["vx_mean"] for u in u_all_n])
    ax.plot(u_all_p, v_all_p, "o", ms=4, color="#2563eb", label="Measured (+u)")
    ax.plot(-u_all_n, v_all_n, "s", ms=4, color="#dc2626", label="Measured (-u)")
    ax.plot(u_plus_tab, v_plus_tab, "-", lw=1.8, color="#1d4ed8", label=f"Fwd LUT (K+={K_plus_0:.3f}, R2={R2_plus:.4f})")
    ax.plot([-u for u in u_minus_tab], [-v for v in v_minus_tab], "-", lw=1.8, color="#b91c1c", label=f"Bwd LUT (K-={K_minus_0:.3f})")
    ax.axvline(u_on_plus, color="#2563eb", ls="--", lw=1.1, label=f"u_on+ = {u_on_plus:.3f}")
    ax.axvline(-u_on_minus, color="#dc2626", ls="--", lw=1.1, label=f"u_on- = -{u_on_minus:.3f}")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_title("E1/E1L: Forward & Backward Steady Map + Gates")
    ax.set_xlabel("Command vx_cmd [m/s]")
    ax.set_ylabel("Steady Body vx_b [m/s]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # (0,1) E2 Step Response & E2b Model
    ax = axes[0, 1]
    for s_row in stack_arr:
        ax.plot(grid, s_row, lw=0.7, alpha=0.35, color="#64748b")
    ax.plot(grid, avg_curve, lw=2.3, color="#0f766e", label="Phase-Locked Mean (16 phases)")
    pred_curve = v0_e2 + (vss_e2 - v0_e2) * np.where(grid > ls_delay, 1.0 - np.exp(-(grid - ls_delay) / ls_tau), 0.0)
    ax.plot(grid, pred_curve, "--", lw=2.0, color="#f59e0b", label=f"1st-Order LS (tau={ls_tau:.3f}s, td={ls_delay:.3f}s)")
    ax.axvline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_title(f"E2/E2b: Step Dynamics (disp={disp_pct:.2f}%, tau_prbs={tau_prbs:.3f}s)")
    ax.set_xlabel("Time Since Step [s]")
    ax.set_ylabel("Body vx_b [m/s]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # (1,0) E3 Lateral & E4 In-Place Yaw
    ax = axes[1, 0]
    for idx_c, c in enumerate(e3_carriers):
        ys_c = [e3_futs[(c, uy, 1)].result()["vy_mean"] for uy in e3_uys]
        ys_cn = [e3_futs[(c, uy, -1)].result()["vy_mean"] for uy in reversed(e3_uys)]
        us_c = [-u for u in reversed(e3_uys)] + e3_uys
        ax.plot(us_c, ys_cn + ys_c, "o-", ms=4, lw=1.4, label=f"E3 vy (c={c:.2f}, Ky={per_carrier[str(c)]['Ky']:.3f})")
    ax.plot(w_inplace_tab, r_inplace_tab, "^--", ms=4, lw=1.6, color="#7c3aed", label=f"E4 In-Place Yaw (w_on={w_on_inplace:.3f})")
    ax.axvline(w_on_inplace, color="#7c3aed", ls=":", lw=1.0)
    ax.set_title(f"E3 Lateral (K_vy={K_vy:.3f}) & E4 In-Place Yaw (K_w={K_omega:.3f})")
    ax.set_xlabel("Command u_y [m/s] or w_cmd [rad/s]")
    ax.set_ylabel("Measured vy_b [m/s] or r [rad/s]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # (1,1) E6 Coast-to-Stop & Pulse Efficiency
    ax = axes[1, 1]
    ax.plot(stop_v_tab, [d * 100.0 for d in stop_d_tab], "o-", lw=2.0, color="#0284c7", label="Coast Stop Distance [cm]")
    ax.set_xlabel("Pre-Stop Speed v_ss [m/s]", color="#0284c7")
    ax.set_ylabel("Coast Distance d_stop [cm]", color="#0284c7")
    ax.tick_params(axis="x", labelcolor="#0284c7")
    ax.tick_params(axis="y", labelcolor="#0284c7")
    ax.grid(True, alpha=0.3)
    ax_top = ax.twiny()
    ax2 = ax_top.twinx()
    ax2.plot([p["duty"] for p in pulses], [p["ratio"] for p in pulses], "s--", lw=1.6, color="#ea580c", label="Pulse Ratio v_bar/v_ref")
    ax_top.set_xlabel("Pulse Duty Cycle [-]", color="#ea580c")
    ax_top.tick_params(axis="x", labelcolor="#ea580c")
    ax2.set_ylabel("Pulse Duty Ratio (v_bar / v_ref)", color="#ea580c")
    ax2.tick_params(axis="y", labelcolor="#ea580c")
    ax.set_title("E6: Coast-to-Stop Table & Gait-Pulse Efficiency", pad=22)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    fig.suptitle("RPO v2 SE(2) Kinematic Identification Summary (E1-E6, 250 Hz MuJoCo)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig_rpo_se2_id.png", dpi=150)
    plt.close(fig)

    elapsed = time.time() - t_start
    print(f"[DONE] Completed E1-E6 in {elapsed:.1f}s -> {out_dir} & {model_json_path}", flush=True)
    return {"fit_se2": fit_se2, "rpo_model": rpo_model, "audit": audit, "elapsed_s": elapsed}


def main() -> None:
    repo_root = _find_repo_root(HERE)
    ap = argparse.ArgumentParser(description="Run full SE(2) E1-E6 identification for RPO.")
    ap.add_argument("--plant", type=Path, default=HERE / "config/plant_rpo.yaml")
    ap.add_argument("--exp", type=Path, default=HERE / "config/experiments_rpo.yaml")
    ap.add_argument("--out", type=Path, default=repo_root / "sim2sim_results/se2_id")
    ap.add_argument(
        "--model-out",
        type=Path,
        default=repo_root / "deploy/roboparty_deploy/src/legged_nav/config/rpo_se2_model.json",
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    run_identification(args.plant, args.exp, args.out, args.model_out, max_workers=args.workers)


if __name__ == "__main__":
    main()
