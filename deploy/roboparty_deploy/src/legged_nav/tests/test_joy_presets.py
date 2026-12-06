"""Unit tests for pure Python + NumPy gamepad preset triggers."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from roboparty_legged_nav.joy_preset_trigger import (
    PRESET_SPECS,
    JoyPresetTrigger,
    JoyTriggerConfig,
    compute_preset_target,
    wrap_to_pi,
)


def _blank_joy() -> tuple[list[float], list[int]]:
    """Return neutral 8-axis, 11-button Xbox-style gamepad snapshot."""
    return [0.0] * 8, [0] * 11


def test_joy_preset_trigger_has_no_rclpy_import() -> None:
    """joy_preset_trigger.py must stay 100% pure Python + NumPy without rclpy."""
    module_path = (
        Path(__file__).resolve().parent.parent
        / "roboparty_legged_nav"
        / "joy_preset_trigger.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "rclpy" not in imported_roots


def test_preset_specs_definitions() -> None:
    """Verify forward_3m and left45_3m preset constants."""
    assert set(PRESET_SPECS.keys()) == {"forward_3m", "left45_3m"}

    fwd = PRESET_SPECS["forward_3m"]
    assert fwd.distance_m == pytest.approx(3.0)
    assert fwd.bearing_rad == pytest.approx(0.0)
    assert fwd.yaw_offset_rad == pytest.approx(0.0)

    left45 = PRESET_SPECS["left45_3m"]
    assert left45.distance_m == pytest.approx(3.0)
    assert left45.bearing_rad == pytest.approx(math.pi / 4.0)
    assert left45.yaw_offset_rad == pytest.approx(math.pi / 4.0)


@pytest.mark.parametrize(
    ("x0", "y0", "yaw0"),
    [
        (0.0, 0.0, 0.0),
        (1.25, -2.5, math.pi / 2.0),
        (-3.4, 0.8, -math.pi / 2.0),
        (5.0, 4.0, 3.0 * math.pi / 4.0),
        (-1.0, -1.0, -3.0 * math.pi / 4.0),
        (0.5, 0.5, math.pi - 0.1),
        (2.0, -3.0, -math.pi + 0.15),
    ],
)
def test_compute_preset_target_arbitrary_poses(
    x0: float, y0: float, yaw0: float
) -> None:
    """Verify exact 3.0 m Euclidean distance, 0/+45 deg bearing, and wrapped yaw."""
    xg_f, yg_f, yawg_f = compute_preset_target("forward_3m", x0, y0, yaw0)
    assert math.hypot(xg_f - x0, yg_f - y0) == pytest.approx(3.0, abs=1e-9)
    bearing_f = wrap_to_pi(math.atan2(yg_f - y0, xg_f - x0) - yaw0)
    assert bearing_f == pytest.approx(0.0, abs=1e-9)
    assert -math.pi < yawg_f <= math.pi
    assert yawg_f == pytest.approx(wrap_to_pi(yaw0), abs=1e-9)

    xg_l, yg_l, yawg_l = compute_preset_target("left45_3m", x0, y0, yaw0)
    assert math.hypot(xg_l - x0, yg_l - y0) == pytest.approx(3.0, abs=1e-9)
    bearing_l = wrap_to_pi(math.atan2(yg_l - y0, xg_l - x0) - yaw0)
    assert bearing_l == pytest.approx(math.pi / 4.0, abs=1e-9)
    assert -math.pi < yawg_l <= math.pi
    assert yawg_l == pytest.approx(wrap_to_pi(yaw0 + math.pi / 4.0), abs=1e-9)


def test_compute_preset_target_unknown_raises() -> None:
    with pytest.raises(ValueError):
        compute_preset_target("backward_5m", 0.0, 0.0, 0.0)


def test_rising_edge_debouncing_dpad_and_buttons() -> None:
    """Held inputs emit once on rising edge and re-arm only after release."""
    trigger = JoyPresetTrigger()

    # D-Pad Up -> forward_3m once while held
    axes, buttons = _blank_joy()
    axes[7] = 1.0
    assert trigger.process(axes, buttons, nav_active=False) == "forward_3m"
    for _ in range(4):
        assert trigger.process(axes, buttons, nav_active=True) is None

    # Release then Start button -> forward_3m once while held
    axes, buttons = _blank_joy()
    assert trigger.process(axes, buttons, nav_active=True) is None
    buttons[7] = 1
    assert trigger.process(axes, buttons, nav_active=False) == "forward_3m"
    assert trigger.process(axes, buttons, nav_active=True) is None

    # Release then D-Pad Left -> left45_3m once while held
    axes, buttons = _blank_joy()
    assert trigger.process(axes, buttons, nav_active=False) is None
    axes[6] = 1.0
    assert trigger.process(axes, buttons, nav_active=False) == "left45_3m"
    assert trigger.process(axes, buttons, nav_active=True) is None

    # Release then Back/Select button -> left45_3m once while held
    axes, buttons = _blank_joy()
    assert trigger.process(axes, buttons, nav_active=False) is None
    buttons[6] = 1
    assert trigger.process(axes, buttons, nav_active=False) == "left45_3m"
    assert trigger.process(axes, buttons, nav_active=True) is None


def test_lb_rb_lt_rt_non_interference() -> None:
    """InferenceNode LB/RB/LT/RT controls must never trigger or cancel presets."""
    trigger = JoyPresetTrigger()
    for nav_active in (False, True):
        # LB (buttons[4]) and RB (buttons[5])
        axes, buttons = _blank_joy()
        buttons[4] = 1
        assert trigger.process(axes, buttons, nav_active=nav_active) is None
        buttons[4] = 0
        buttons[5] = 1
        assert trigger.process(axes, buttons, nav_active=nav_active) is None

        # LT (axes[2]) and RT (axes[5]) across full range [-1, +1]
        for val in (-1.0, -0.5, 1.0):
            axes, buttons = _blank_joy()
            axes[2] = val
            assert trigger.process(axes, buttons, nav_active=nav_active) is None
            axes[2] = 0.0
            axes[5] = val
            assert trigger.process(axes, buttons, nav_active=nav_active) is None


def test_dpad_down_cancel() -> None:
    """D-Pad Down cancels on rising edge; D-Pad Right does not."""
    trigger = JoyPresetTrigger()

    axes, buttons = _blank_joy()
    axes[6] = -1.0  # D-Pad Right
    assert trigger.process(axes, buttons, nav_active=True) is None

    axes, buttons = _blank_joy()
    axes[7] = -1.0  # D-Pad Down
    assert trigger.process(axes, buttons, nav_active=True) == "cancel"
    assert trigger.process(axes, buttons, nav_active=True) is None

    # Release and re-press works even when nav_active=False
    axes, buttons = _blank_joy()
    assert trigger.process(axes, buttons, nav_active=False) is None
    axes[7] = -1.0
    assert trigger.process(axes, buttons, nav_active=False) == "cancel"


def test_manual_override_cancel_right_stick() -> None:
    """Right stick deflection above threshold cancels only when nav_active=True."""
    trigger = JoyPresetTrigger()

    # Ignored when nav_active=False
    for ax_idx in (3, 4):
        for val in (-0.8, 0.8):
            axes, buttons = _blank_joy()
            axes[ax_idx] = val
            assert trigger.process(axes, buttons, nav_active=False) is None

    # Small deadband noise ignored even when nav_active=True
    axes, buttons = _blank_joy()
    axes[3] = 0.24
    axes[4] = -0.25
    assert trigger.process(axes, buttons, nav_active=True) is None

    # Deflection > 0.25 triggers manual_override_cancel when nav_active=True
    for ax_idx in (3, 4):
        for val in (-0.26, 0.5):
            axes, buttons = _blank_joy()
            axes[ax_idx] = val
            assert (
                trigger.process(axes, buttons, nav_active=True)
                == "manual_override_cancel"
            )


def test_manual_override_cancel_abxy_buttons() -> None:
    """A/B/X/Y rising edge cancels only when nav_active=True."""
    trigger = JoyPresetTrigger()

    for btn_idx in (0, 1, 2, 3):
        # Pressing while nav_active=False does not cancel
        axes, buttons = _blank_joy()
        buttons[btn_idx] = 1
        assert trigger.process(axes, buttons, nav_active=False) is None
        # Holding across nav_active=False -> True must NOT spuriously trigger
        assert trigger.process(axes, buttons, nav_active=True) is None

        # Releasing and pressing while nav_active=True triggers override cancel
        axes, buttons = _blank_joy()
        assert trigger.process(axes, buttons, nav_active=True) is None
        buttons[btn_idx] = 1
        assert (
            trigger.process(axes, buttons, nav_active=True) == "manual_override_cancel"
        )
        # Debounced while held
        assert trigger.process(axes, buttons, nav_active=True) is None


def test_short_empty_and_nonfinite_arrays_safety() -> None:
    """Short, empty, None, NumPy, or non-finite Joy arrays never raise errors."""
    trigger = JoyPresetTrigger()

    assert trigger.process([], [], nav_active=False) is None
    assert trigger.process(None, None, nav_active=True) is None
    assert trigger.process([0.0, 0.0], [0], nav_active=True) is None
    assert (
        trigger.process(
            np.array([float("nan"), float("inf"), -float("inf")]),
            np.array([0]),
            nav_active=True,
        )
        is None
    )

    # Short arrays still match valid lower indices safely
    assert (
        trigger.process([0.0, 0.0, 0.0, 0.6], [], nav_active=True)
        == "manual_override_cancel"
    )
    assert (
        trigger.process([], [0, 1], nav_active=True) == "manual_override_cancel"
    )


def test_disabled_trigger_returns_none() -> None:
    """Disabled JoyTriggerConfig suppresses all preset and cancel triggers."""
    trigger = JoyPresetTrigger(JoyTriggerConfig(enabled=False))
    axes, buttons = _blank_joy()
    axes[7] = 1.0
    buttons[7] = 1
    assert trigger.process(axes, buttons, nav_active=True) is None
