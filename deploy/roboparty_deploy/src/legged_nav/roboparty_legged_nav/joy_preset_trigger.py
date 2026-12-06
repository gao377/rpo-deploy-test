"""Pure Python + NumPy gamepad preset trigger and manual override logic."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians to (-pi, pi]."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


@dataclass(frozen=True)
class PresetSpec:
    """Relative SE(2) navigation preset definition."""

    name: str
    distance_m: float
    bearing_rad: float
    yaw_offset_rad: float
    label: str


PRESET_SPECS: dict[str, PresetSpec] = {
    "forward_3m": PresetSpec(
        name="forward_3m",
        distance_m=3.0,
        bearing_rad=0.0,
        yaw_offset_rad=0.0,
        label="Forward 3.0 m",
    ),
    "left45_3m": PresetSpec(
        name="left45_3m",
        distance_m=3.0,
        bearing_rad=math.pi / 4.0,
        yaw_offset_rad=math.pi / 4.0,
        label="Front-Left 45 deg 3.0 m",
    ),
}


def compute_preset_target(
    preset_name: str, x0: float, y0: float, yaw0: float
) -> tuple[float, float, float]:
    """Compute world-frame target (xg, yg, yawg) relative to current pose."""
    if preset_name not in PRESET_SPECS:
        raise ValueError(
            f"Unknown preset '{preset_name}'; expected one of {sorted(PRESET_SPECS.keys())}."
        )
    spec = PRESET_SPECS[preset_name]
    theta = float(yaw0) + spec.bearing_rad
    xg = float(x0) + spec.distance_m * math.cos(theta)
    yg = float(y0) + spec.distance_m * math.sin(theta)
    yawg = wrap_to_pi(float(yaw0) + spec.yaw_offset_rad)
    return (xg, yg, yawg)


@dataclass
class JoyTriggerConfig:
    """Gamepad axis/button mapping for preset navigation triggers."""

    enabled: bool = True
    dpad_lr_axis: int = 6
    dpad_ud_axis: int = 7
    forward_button: int = 7  # Start
    left45_button: int = 6  # Back / Select
    axis_threshold: float = 0.5
    stick_override_threshold: float = 0.25
    stick_override_axes: tuple[int, int] = (3, 4)
    override_buttons: tuple[int, ...] = (0, 1, 2, 3)  # A, B, X, Y


class JoyPresetTrigger:
    """Edge-triggered gamepad preset detector with manual override safety."""

    def __init__(self, config: JoyTriggerConfig | None = None) -> None:
        self.config = config if config is not None else JoyTriggerConfig()
        self._prev_forward_pressed: bool = False
        self._prev_left45_pressed: bool = False
        self._prev_cancel_pressed: bool = False
        self._prev_override_btns: dict[int, bool] = {}

    def reset(self) -> None:
        """Clear latched edge-detection state."""
        self._prev_forward_pressed = False
        self._prev_left45_pressed = False
        self._prev_cancel_pressed = False
        self._prev_override_btns.clear()

    @staticmethod
    def _get_axis(axes: Sequence[float] | np.ndarray, idx: int) -> float:
        if idx < 0 or idx >= len(axes):
            return 0.0
        val = float(axes[idx])
        return val if math.isfinite(val) else 0.0

    @staticmethod
    def _is_button_pressed(buttons: Sequence[int] | np.ndarray, idx: int) -> bool:
        if idx < 0 or idx >= len(buttons):
            return False
        return bool(buttons[idx] == 1)

    def process(
        self,
        axes: Sequence[float] | np.ndarray | None,
        buttons: Sequence[int] | np.ndarray | None,
        nav_active: bool = False,
    ) -> str | None:
        """Process a gamepad snapshot and return a trigger event name or None."""
        cfg = self.config
        if not cfg.enabled:
            self.reset()
            return None

        safe_axes: Sequence[float] | np.ndarray = () if axes is None else axes
        safe_buttons: Sequence[int] | np.ndarray = () if buttons is None else buttons

        dpad_ud = self._get_axis(safe_axes, cfg.dpad_ud_axis)
        dpad_lr = self._get_axis(safe_axes, cfg.dpad_lr_axis)

        forward_pressed = (
            dpad_ud > cfg.axis_threshold
            or self._is_button_pressed(safe_buttons, cfg.forward_button)
        )
        left45_pressed = (
            dpad_lr > cfg.axis_threshold
            or self._is_button_pressed(safe_buttons, cfg.left45_button)
        )
        cancel_pressed = dpad_ud < -cfg.axis_threshold

        forward_rising = forward_pressed and not self._prev_forward_pressed
        left45_rising = left45_pressed and not self._prev_left45_pressed
        cancel_rising = cancel_pressed and not self._prev_cancel_pressed

        self._prev_forward_pressed = forward_pressed
        self._prev_left45_pressed = left45_pressed
        self._prev_cancel_pressed = cancel_pressed

        override_btn_rising = False
        for btn_idx in cfg.override_buttons:
            pressed = self._is_button_pressed(safe_buttons, btn_idx)
            prev = self._prev_override_btns.get(btn_idx, False)
            if pressed and not prev:
                override_btn_rising = True
            self._prev_override_btns[btn_idx] = pressed

        stick_override_active = any(
            abs(self._get_axis(safe_axes, ax_idx)) > cfg.stick_override_threshold
            for ax_idx in cfg.stick_override_axes
        )

        if cancel_rising:
            return "cancel"

        if nav_active and (stick_override_active or override_btn_rising):
            return "manual_override_cancel"

        if forward_rising:
            return "forward_3m"

        if left45_rising:
            return "left45_3m"

        return None
