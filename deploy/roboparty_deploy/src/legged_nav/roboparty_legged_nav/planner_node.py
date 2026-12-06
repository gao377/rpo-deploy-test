"""ROS 2 Humble node wrapping SE2LocalPlanner for RPO legged navigation."""

from __future__ import annotations

import json
import math
from typing import Sequence

from geometry_msgs.msg import PoseArray, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from roboparty_legged_nav.se2_local_planner import (
    CircularObstacle,
    PlannerConfig,
    SE2LocalPlanner,
    Waypoint,
)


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

        self._planner = SE2LocalPlanner(cfg)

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
        self._last_odom_rx_time: rclpy.time.Time | None = None
        self._last_step_time: rclpy.time.Time | None = None

        # Match C++ InferenceNode /cmd_vel subscription QoS (BEST_EFFORT, KEEP_LAST, depth=1)
        cmd_vel_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._cmd_vel_pub = self.create_publisher(
            Twist, str(self.get_parameter("cmd_vel_topic").value), cmd_vel_qos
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
        self.create_service(
            Trigger,
            str(self.get_parameter("cancel_service").value),
            self._cancel_srv_cb,
        )

        self._timer = self.create_timer(self._nominal_dt, self._control_timer_cb)
        self.get_logger().info(
            f"SE2PlannerNode ready at {rate_hz:.1f} Hz "
            f"(odom={self.get_parameter('odom_topic').value}, "
            f"cmd_vel={self.get_parameter('cmd_vel_topic').value})"
        )

    def _odom_cb(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        self._pos_xy = (float(pose.position.x), float(pose.position.y))
        self._yaw = _yaw_from_quaternion(
            float(pose.orientation.x),
            float(pose.orientation.y),
            float(pose.orientation.z),
            float(pose.orientation.w),
        )
        if msg.header.frame_id:
            self._odom_frame = msg.header.frame_id
        self._last_odom_rx_time = self.get_clock().now()

    def _goal_cb(self, msg: PoseStamped) -> None:
        x = float(msg.pose.position.x)
        y = float(msg.pose.position.y)
        yaw = _yaw_from_quaternion(
            float(msg.pose.orientation.x),
            float(msg.pose.orientation.y),
            float(msg.pose.orientation.z),
            float(msg.pose.orientation.w),
        )
        self._planner.set_goal(x, y, yaw)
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

    def _cancel_srv_cb(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self._planner.cancel()
        self._cmd_vel_pub.publish(Twist())
        response.success = True
        response.message = "SE(2) navigation cancelled"
        self.get_logger().info("Navigation cancelled via /cancel_nav service.")
        return response

    def _control_timer_cb(self) -> None:
        now = self.get_clock().now()
        if self._last_step_time is None:
            dt = self._nominal_dt
        else:
            raw_dt = (now - self._last_step_time).nanoseconds * 1e-9
            dt = min(max(raw_dt, 0.5 * self._nominal_dt), 2.0 * self._nominal_dt)
        self._last_step_time = now

        if self._last_odom_rx_time is None:
            odom_age_s = float("inf")
        else:
            odom_age_s = max(0.0, (now - self._last_odom_rx_time).nanoseconds * 1e-9)

        cmd, state = self._planner.compute_cmd_vel(
            self._pos_xy, self._yaw, dt, odom_age_s=odom_age_s
        )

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
