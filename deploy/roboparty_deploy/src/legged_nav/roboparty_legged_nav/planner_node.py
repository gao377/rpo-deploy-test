"""ROS 2 Humble node wrapping SE2LocalPlanner for RPO legged navigation."""

from __future__ import annotations

import inspect
import json
import math
import os
from typing import Sequence

from geometry_msgs.msg import PoseArray, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Joy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from roboparty_legged_nav.joy_preset_trigger import (
    JoyPresetTrigger,
    JoyTriggerConfig,
    PRESET_SPECS,
    compute_preset_target,
)
from roboparty_legged_nav.se2_local_planner import (
    CircularObstacle,
    PlannerConfig,
    PlannerState,
    SE2LocalPlanner,
    Waypoint,
)

try:
    from roboparty_legged_nav.kinematic_model import SE2KinematicModel
except ImportError:
    SE2KinematicModel = None


def _yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Extract planar yaw (rad) from quaternion (x, y, z, w)."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(siny_cosp, cosy_cosp))


def _quaternion_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    """Convert planar yaw (rad) to quaternion (x, y, z, w)."""
    half = 0.5 * float(yaw)
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _parse_obstacles_flat(
    flat: Sequence[float], margin: float
) -> tuple[list[CircularObstacle], bool]:
    """Parse [x1, y1, r1, ...] into CircularObstacle instances."""
    count = len(flat) // 3
    truncated = (len(flat) % 3) != 0
    obstacles: list[CircularObstacle] = []
    for i in range(count):
        base = 3 * i
        obstacles.append(
            CircularObstacle(
                x=float(flat[base]),
                y=float(flat[base + 1]),
                radius=float(flat[base + 2]),
                margin=float(margin),
            )
        )
    return obstacles, truncated


class SE2PlannerNode(Node):
    """50 Hz SE(2) local planner ROS 2 node for RPO humanoid."""

    def __init__(self) -> None:
        super().__init__("se2_planner_node")

        # Topics, frames, and timing
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("goal_topic", "/goal_pose")
        self.declare_parameter("waypoints_topic", "/waypoints")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("local_plan_topic", "/local_plan")
        self.declare_parameter("nav_state_topic", "/nav_state")
        self.declare_parameter("cancel_service", "/cancel_nav")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("control_rate_hz", 50.0)
        self.declare_parameter("preview_horizon_s", 2.5)
        self.declare_parameter("preview_step_dt", 0.1)

        # Kinematic model parameters
        self.declare_parameter("use_kinematic_model", True)
        self.declare_parameter("kinematic_model_file", "rpo_se2_model.json")

        # Gamepad preset trigger parameters
        self.declare_parameter("joy_topic", "/joy")
        self.declare_parameter("joy_presets_enabled", True)
        self.declare_parameter("joy_auto_enable_cmd_vel", True)
        self.declare_parameter("joy_dpad_lr_axis", 6)
        self.declare_parameter("joy_dpad_ud_axis", 7)
        self.declare_parameter("joy_forward_button", 7)
        self.declare_parameter("joy_left45_button", 6)
        self.declare_parameter("joy_axis_threshold", 0.5)
        self.declare_parameter("joy_stick_override_threshold", 0.25)

        # Virtual obstacles [x1, y1, r1, ...]
        self.declare_parameter("obstacle_margin", 0.25)
        self.declare_parameter("obstacles_flat", rclpy.Parameter.Type.DOUBLE_ARRAY)

        # PlannerConfig parameters
        defaults = PlannerConfig()
        for field_name in (
            "vx_min",
            "vx_max",
            "vy_min",
            "vy_max",
            "wz_min",
            "wz_max",
            "max_acc_x",
            "max_acc_y",
            "max_acc_yaw",
            "cruise_speed",
            "k_cruise_xy",
            "k_dock_xy",
            "k_yaw",
            "min_heading_scale",
            "pass_radius",
            "dock_radius",
            "dock_exit_radius",
            "pos_tol",
            "yaw_tol",
            "goal_reenter_pos_tol",
            "goal_reenter_yaw_tol",
            "turn_start_rad",
            "turn_stop_rad",
            "obs_influence_m",
            "obs_repulse_gain",
            "obs_swirl_gain",
            "max_odom_age_s",
        ):
            self.declare_parameter(field_name, float(getattr(defaults, field_name)))

        cfg = PlannerConfig(
            vx_min=float(self.get_parameter("vx_min").value),
            vx_max=float(self.get_parameter("vx_max").value),
            vy_min=float(self.get_parameter("vy_min").value),
            vy_max=float(self.get_parameter("vy_max").value),
            wz_min=float(self.get_parameter("wz_min").value),
            wz_max=float(self.get_parameter("wz_max").value),
            max_acc_x=float(self.get_parameter("max_acc_x").value),
            max_acc_y=float(self.get_parameter("max_acc_y").value),
            max_acc_yaw=float(self.get_parameter("max_acc_yaw").value),
            cruise_speed=float(self.get_parameter("cruise_speed").value),
            k_cruise_xy=float(self.get_parameter("k_cruise_xy").value),
            k_dock_xy=float(self.get_parameter("k_dock_xy").value),
            k_yaw=float(self.get_parameter("k_yaw").value),
            min_heading_scale=float(self.get_parameter("min_heading_scale").value),
            pass_radius=float(self.get_parameter("pass_radius").value),
            dock_radius=float(self.get_parameter("dock_radius").value),
            dock_exit_radius=float(self.get_parameter("dock_exit_radius").value),
            pos_tol=float(self.get_parameter("pos_tol").value),
            yaw_tol=float(self.get_parameter("yaw_tol").value),
            goal_reenter_pos_tol=float(
                self.get_parameter("goal_reenter_pos_tol").value
            ),
            goal_reenter_yaw_tol=float(
                self.get_parameter("goal_reenter_yaw_tol").value
            ),
            turn_start_rad=float(self.get_parameter("turn_start_rad").value),
            turn_stop_rad=float(self.get_parameter("turn_stop_rad").value),
            obs_influence_m=float(self.get_parameter("obs_influence_m").value),
            obs_repulse_gain=float(self.get_parameter("obs_repulse_gain").value),
            obs_swirl_gain=float(self.get_parameter("obs_swirl_gain").value),
            max_odom_age_s=float(self.get_parameter("max_odom_age_s").value),
        )

        use_kinematic_model = bool(self.get_parameter("use_kinematic_model").value)
        kinematic_model_file = str(self.get_parameter("kinematic_model_file").value)
        kinematic_model = self._maybe_load_kinematic_model(
            use_kinematic_model, kinematic_model_file
        )
        self._planner = self._build_planner(cfg, kinematic_model)
        self._vel_kwarg_name = self._detect_vel_kwarg_name()

        obstacle_margin = float(self.get_parameter("obstacle_margin").value)
        obs_flat = self.get_parameter("obstacles_flat").value or []
        obstacles, truncated = _parse_obstacles_flat(obs_flat, obstacle_margin)
        if truncated:
            self.get_logger().warning(
                "obstacles_flat length is not a multiple of 3; trailing entries ignored."
            )
        if obstacles:
            self._planner.set_obstacles(obstacles)
            self.get_logger().info(f"Loaded {len(obstacles)} virtual obstacle(s).")

        self._odom_frame = str(self.get_parameter("odom_frame").value)
        rate_hz = max(1.0, float(self.get_parameter("control_rate_hz").value))
        self._nominal_dt = 1.0 / rate_hz
        self._preview_horizon_s = float(self.get_parameter("preview_horizon_s").value)
        self._preview_step_dt = float(self.get_parameter("preview_step_dt").value)

        self._pos_xy: tuple[float, float] = (0.0, 0.0)
        self._yaw: float = 0.0
        self._vel_body: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_odom_rx_time: rclpy.time.Time | None = None
        self._last_step_time: rclpy.time.Time | None = None

        self._joy_auto_enable_cmd_vel = bool(
            self.get_parameter("joy_auto_enable_cmd_vel").value
        )
        joy_cfg = JoyTriggerConfig(
            enabled=bool(self.get_parameter("joy_presets_enabled").value),
            dpad_lr_axis=int(self.get_parameter("joy_dpad_lr_axis").value),
            dpad_ud_axis=int(self.get_parameter("joy_dpad_ud_axis").value),
            forward_button=int(self.get_parameter("joy_forward_button").value),
            left45_button=int(self.get_parameter("joy_left45_button").value),
            axis_threshold=float(self.get_parameter("joy_axis_threshold").value),
            stick_override_threshold=float(
                self.get_parameter("joy_stick_override_threshold").value
            ),
        )
        self._joy_trigger = JoyPresetTrigger(joy_cfg)

        # Match C++ InferenceNode /cmd_vel and /joy QoS (BEST_EFFORT, KEEP_LAST, depth=1)
        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._cmd_vel_pub = self.create_publisher(
            Twist, str(self.get_parameter("cmd_vel_topic").value), best_effort_qos
        )
        self._local_plan_pub = self.create_publisher(
            Path, str(self.get_parameter("local_plan_topic").value), 10
        )
        self._nav_state_pub = self.create_publisher(
            String, str(self.get_parameter("nav_state_topic").value), 10
        )

        self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self._odom_cb,
            10,
        )
        self.create_subscription(
            PoseStamped,
            str(self.get_parameter("goal_topic").value),
            self._goal_cb,
            10,
        )
        self.create_subscription(
            PoseArray,
            str(self.get_parameter("waypoints_topic").value),
            self._waypoints_cb,
            10,
        )
        joy_topic = str(self.get_parameter("joy_topic").value)
        self.create_subscription(
            Joy,
            joy_topic,
            self._joy_cb,
            best_effort_qos,
        )

        self._enable_cmd_vel_client = self.create_client(Trigger, "/enable_cmd_vel")

        self.create_service(
            Trigger,
            str(self.get_parameter("cancel_service").value),
            self._cancel_srv_cb,
        )
        self.create_service(
            Trigger,
            "/nav_forward_3m",
            self._nav_forward_3m_srv_cb,
        )
        self.create_service(
            Trigger,
            "/nav_left45_3m",
            self._nav_left45_3m_srv_cb,
        )

        self._timer = self.create_timer(self._nominal_dt, self._control_timer_cb)
        self.get_logger().info(
            f"SE2PlannerNode ready at {rate_hz:.1f} Hz "
            f"(odom={self.get_parameter('odom_topic').value}, "
            f"cmd_vel={self.get_parameter('cmd_vel_topic').value}, "
            f"joy={joy_topic}, presets_enabled={joy_cfg.enabled})"
        )

    def _resolve_kinematic_model_path(self, model_file: str) -> str | None:
        """Resolve kinematic model JSON path from absolute, share, or source config."""
        if not model_file:
            return None
        if os.path.isabs(model_file):
            return model_file if os.path.isfile(model_file) else None

        candidates: list[str] = []
        try:
            from ament_index_python.packages import get_package_share_directory

            share_dir = get_package_share_directory("roboparty_legged_nav")
            candidates.append(os.path.join(share_dir, "config", model_file))
        except Exception:
            pass

        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidates.append(os.path.join(pkg_root, "config", model_file))
        candidates.append(os.path.abspath(model_file))

        for path in candidates:
            if os.path.isfile(path):
                return path
        return None

    def _maybe_load_kinematic_model(
        self, use_kinematic_model: bool, model_file: str
    ) -> object | None:
        """Load SE2KinematicModel defensively when enabled and available."""
        if not use_kinematic_model:
            self.get_logger().info("Kinematic model disabled by parameter.")
            return None
        if SE2KinematicModel is None:
            self.get_logger().warning(
                "SE2KinematicModel module not available; running without kinematic model."
            )
            return None

        resolved = self._resolve_kinematic_model_path(model_file)
        if resolved is not None:
            for loader_name in ("from_json", "load_json", "from_file", "load"):
                loader = getattr(SE2KinematicModel, loader_name, None)
                if callable(loader):
                    try:
                        model = loader(resolved)
                        self.get_logger().info(
                            f"Loaded SE2KinematicModel from '{resolved}'."
                        )
                        return model
                    except Exception as exc:
                        self.get_logger().warning(
                            f"Failed loading kinematic model '{resolved}' via {loader_name}: {exc}"
                        )
                        break

        default_loader = getattr(SE2KinematicModel, "load_default", None)
        if callable(default_loader):
            try:
                model = default_loader()
                self.get_logger().info(
                    f"Using SE2KinematicModel.load_default() (file '{model_file}' not found)."
                )
                return model
            except Exception as exc:
                self.get_logger().warning(
                    f"SE2KinematicModel.load_default() failed: {exc}"
                )
        return None

    def _build_planner(
        self, cfg: PlannerConfig, kinematic_model: object | None
    ) -> SE2LocalPlanner:
        """Instantiate SE2LocalPlanner with optional kinematic_model kwarg."""
        try:
            params = inspect.signature(SE2LocalPlanner.__init__).parameters
            if "kinematic_model" in params:
                return SE2LocalPlanner(cfg, kinematic_model=kinematic_model)
        except (TypeError, ValueError):
            pass
        return SE2LocalPlanner(cfg)

    def _detect_vel_kwarg_name(self) -> str | None:
        """Inspect compute_cmd_vel once for body-velocity keyword parameter."""
        try:
            params = inspect.signature(self._planner.compute_cmd_vel).parameters
        except (TypeError, ValueError):
            return None
        for candidate in (
            "measured_vel_b",
            "vel_body",
            "body_vel",
            "v_body",
            "current_vel",
            "odom_vel",
        ):
            if candidate in params:
                return candidate
        return None

    def _current_odom_age_s(self, now: rclpy.time.Time | None = None) -> float:
        if self._last_odom_rx_time is None:
            return float("inf")
        ref = now if now is not None else self.get_clock().now()
        return max(0.0, (ref - self._last_odom_rx_time).nanoseconds * 1e-9)

    def _odom_cb(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        self._pos_xy = (float(pose.position.x), float(pose.position.y))
        self._yaw = _yaw_from_quaternion(
            float(pose.orientation.x),
            float(pose.orientation.y),
            float(pose.orientation.z),
            float(pose.orientation.w),
        )
        twist = msg.twist.twist
        self._vel_body = (
            float(twist.linear.x),
            float(twist.linear.y),
            float(twist.angular.z),
        )
        if msg.header.frame_id:
            self._odom_frame = msg.header.frame_id
        self._last_odom_rx_time = self.get_clock().now()

    def _set_goal_with_start(self, x: float, y: float, yaw: float) -> None:
        try:
            self._planner.set_goal(x, y, yaw, start_xy=self._pos_xy)
        except TypeError:
            self._planner.set_goal(x, y, yaw)
        if hasattr(self._planner, "_seg_start_xy"):
            self._planner._seg_start_xy = np.asarray(self._pos_xy, dtype=np.float64)

    def _goal_cb(self, msg: PoseStamped) -> None:
        x = float(msg.pose.position.x)
        y = float(msg.pose.position.y)
        yaw = _yaw_from_quaternion(
            float(msg.pose.orientation.x),
            float(msg.pose.orientation.y),
            float(msg.pose.orientation.z),
            float(msg.pose.orientation.w),
        )
        self._set_goal_with_start(x, y, yaw)
        self.get_logger().info(f"Received goal: x={x:.3f}, y={y:.3f}, yaw={yaw:.3f}")

    def _waypoints_cb(self, msg: PoseArray) -> None:
        waypoints = [
            Waypoint(
                x=float(p.position.x),
                y=float(p.position.y),
                yaw=_yaw_from_quaternion(
                    float(p.orientation.x),
                    float(p.orientation.y),
                    float(p.orientation.z),
                    float(p.orientation.w),
                ),
            )
            for p in msg.poses
        ]
        self._planner.set_waypoints(waypoints)
        self.get_logger().info(f"Received {len(waypoints)} waypoint(s).")

    def _enable_cmd_vel_async(self) -> None:
        if not self._joy_auto_enable_cmd_vel:
            return
        if not self._enable_cmd_vel_client.service_is_ready():
            self.get_logger().warning(
                "/enable_cmd_vel service not ready; press 'Y' or start inference_node if robot is still in joy mode."
            )
            return
        future = self._enable_cmd_vel_client.call_async(Trigger.Request())
        future.add_done_callback(self._on_enable_cmd_vel_done)

    def _on_enable_cmd_vel_done(self, future) -> None:
        try:
            res = future.result()
        except Exception as exc:
            self.get_logger().warning(f"Async /enable_cmd_vel call failed: {exc}")
            return
        if res is not None and res.success:
            self.get_logger().info(f"/enable_cmd_vel -> {res.message}")
        elif res is not None:
            self.get_logger().warning(
                f"/enable_cmd_vel returned success=False: {res.message}"
            )

    def _trigger_preset(self, preset_name: str, source: str) -> tuple[bool, str]:
        odom_age_s = self._current_odom_age_s()
        if (
            self._last_odom_rx_time is None
            or odom_age_s > self._planner.config.max_odom_age_s
        ):
            msg = (
                f"Cannot trigger preset '{preset_name}': no recent valid /odom "
                f"(odom_age_s={odom_age_s:.3f}s, max={self._planner.config.max_odom_age_s:.3f}s)."
            )
            self.get_logger().warning(msg)
            return False, msg

        self._enable_cmd_vel_async()

        x0, y0 = self._pos_xy
        yaw0 = self._yaw
        if hasattr(self._planner, "set_preset_goal"):
            wp = self._planner.set_preset_goal(preset_name, [x0, y0], yaw0)
            xg, yg, yawg = float(wp.x), float(wp.y), float(wp.yaw)
        else:
            xg, yg, yawg = compute_preset_target(preset_name, x0, y0, yaw0)
            self._set_goal_with_start(xg, yg, yawg)

        spec = PRESET_SPECS[preset_name]
        msg = (
            f"Preset '{spec.label}' ({preset_name}) started via {source}: "
            f"start=({x0:.3f}, {y0:.3f}, yaw={yaw0:.3f}) -> "
            f"target=({xg:.3f}, {yg:.3f}, yaw={yawg:.3f})"
        )
        self.get_logger().info(msg)
        return True, msg

    def _joy_cb(self, msg: Joy) -> None:
        nav_active = self._planner.status()["state"] != PlannerState.IDLE.value
        event = self._joy_trigger.process(msg.axes, msg.buttons, nav_active=nav_active)
        if event is None:
            return

        if event in PRESET_SPECS:
            self._trigger_preset(event, source="/joy")
        elif event == "cancel":
            self._planner.cancel()
            self._cmd_vel_pub.publish(Twist())
            self.get_logger().info("Navigation cancelled via gamepad D-Pad Down.")
        elif event == "manual_override_cancel":
            self._planner.cancel()
            self._cmd_vel_pub.publish(Twist())
            self.get_logger().warning(
                "Navigation cancelled due to gamepad manual override (Right Stick or A/B/X/Y)."
            )

    def _nav_forward_3m_srv_cb(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        ok, msg = self._trigger_preset("forward_3m", source="/nav_forward_3m")
        response.success = ok
        response.message = msg
        return response

    def _nav_left45_3m_srv_cb(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        ok, msg = self._trigger_preset("left45_3m", source="/nav_left45_3m")
        response.success = ok
        response.message = msg
        return response

    def _cancel_srv_cb(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self._planner.cancel()
        self._cmd_vel_pub.publish(Twist())
        response.success = True
        response.message = "SE(2) navigation cancelled"
        self.get_logger().info("Navigation cancelled via /cancel_nav service.")
        return response

    def _compute_planner_step(
        self, dt: float, odom_age_s: float
    ) -> tuple[np.ndarray, PlannerState]:
        if self._vel_kwarg_name is not None:
            try:
                return self._planner.compute_cmd_vel(
                    self._pos_xy,
                    self._yaw,
                    dt,
                    odom_age_s=odom_age_s,
                    **{self._vel_kwarg_name: self._vel_body},
                )
            except TypeError:
                pass
        return self._planner.compute_cmd_vel(
            self._pos_xy, self._yaw, dt, odom_age_s=odom_age_s
        )

    def _control_timer_cb(self) -> None:
        now = self.get_clock().now()
        if self._last_step_time is None:
            dt = self._nominal_dt
        else:
            raw_dt = (now - self._last_step_time).nanoseconds * 1e-9
            dt = min(max(raw_dt, 0.5 * self._nominal_dt), 2.0 * self._nominal_dt)
        self._last_step_time = now

        odom_age_s = self._current_odom_age_s(now)
        cmd, state = self._compute_planner_step(dt, odom_age_s)

        twist = Twist()
        twist.linear.x = float(cmd[0])
        twist.linear.y = float(cmd[1])
        twist.angular.z = float(cmd[2])
        self._cmd_vel_pub.publish(twist)

        preview = self._planner.sample_preview_path(
            self._pos_xy,
            self._yaw,
            horizon_s=self._preview_horizon_s,
            step_dt=self._preview_step_dt,
        )
        path_msg = Path()
        now_msg = now.to_msg()
        path_msg.header.stamp = now_msg
        path_msg.header.frame_id = self._odom_frame
        for row in preview:
            pose_st = PoseStamped()
            pose_st.header = path_msg.header
            pose_st.pose.position.x = float(row[0])
            pose_st.pose.position.y = float(row[1])
            qx, qy, qz, qw = _quaternion_from_yaw(float(row[2]))
            pose_st.pose.orientation.x = qx
            pose_st.pose.orientation.y = qy
            pose_st.pose.orientation.z = qz
            pose_st.pose.orientation.w = qw
            path_msg.poses.append(pose_st)
        self._local_plan_pub.publish(path_msg)

        status = self._planner.status()
        status["odom_age_s"] = None if math.isinf(odom_age_s) else round(odom_age_s, 4)
        status["state"] = state.value
        state_msg = String()
        state_msg.data = json.dumps(status)
        self._nav_state_pub.publish(state_msg)


def main(args: list[str] | None = None) -> None:
    """Entry point for se2_planner_node."""
    rclpy.init(args=args)
    node = SE2PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._cmd_vel_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
