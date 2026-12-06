"""CLI utility to send SE(2) goals, waypoint routes, presets, or cancel commands."""

from __future__ import annotations

import argparse
import math
import time

from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger

from roboparty_legged_nav.joy_preset_trigger import (
    PRESET_SPECS,
    compute_preset_target,
)


PRESETS: dict[str, list[tuple[float, float, float]]] = {
    "l_route": [(1.8, 0.0, 0.0), (1.8, 1.4, 90.0), (0.0, 1.4, 180.0)],
    "square": [(1.5, 0.0, 0.0), (1.5, 1.5, 90.0), (0.0, 1.5, 180.0), (0.0, 0.0, 0.0)],
    "corridor": [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0)],
}

RELATIVE_PRESET_SERVICES: dict[str, str] = {
    "forward_3m": "/nav_forward_3m",
    "left45_3m": "/nav_left45_3m",
}


def _yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.atan2(siny_cosp, cosy_cosp))


def _pose_from_xy_yaw_rad(x: float, y: float, yaw_rad: float) -> Pose:
    pose = Pose()
    pose.position.x = float(x)
    pose.position.y = float(y)
    pose.orientation.z = math.sin(0.5 * yaw_rad)
    pose.orientation.w = math.cos(0.5 * yaw_rad)
    return pose


def _pose_from_xy_yaw_deg(x: float, y: float, yaw_deg: float) -> Pose:
    return _pose_from_xy_yaw_rad(x, y, math.radians(yaw_deg))


def _parse_waypoints_spec(spec: str) -> list[tuple[float, float, float]]:
    waypoints: list[tuple[float, float, float]] = []
    for raw_item in spec.split(";"):
        item = raw_item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(",")]
        if len(parts) != 3:
            raise ValueError(
                f"Invalid waypoint '{item}'; expected 'x,y,yaw_deg' entries separated by ';'."
            )
        waypoints.append((float(parts[0]), float(parts[1]), float(parts[2])))
    if not waypoints:
        raise ValueError("No valid waypoints found in --waypoints specification.")
    return waypoints


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Send SE(2) navigation goal, waypoints, preset, or cancel command."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--goal",
        nargs=3,
        type=float,
        metavar=("X", "Y", "YAW_DEG"),
        help="Single SE(2) goal in meters and degrees.",
    )
    group.add_argument(
        "--waypoints",
        type=str,
        help='Semicolon-separated waypoints: "x1,y1,yaw1_deg;x2,y2,yaw2_deg;..."',
    )
    group.add_argument(
        "--preset",
        choices=sorted(list(PRESETS.keys()) + list(PRESET_SPECS.keys())),
        help="Built-in waypoint route or relative SE(2) preset.",
    )
    group.add_argument(
        "--cancel",
        action="store_true",
        help="Call /cancel_nav service to stop active navigation.",
    )
    parser.add_argument(
        "--frame-id",
        default="odom",
        help="Header frame_id for PoseStamped/PoseArray messages (default: odom).",
    )
    parser.add_argument(
        "--wait-sec",
        type=float,
        default=1.0,
        help="Max seconds to wait for ROS 2 discovery (default: 1.0).",
    )
    return parser


def _wait_for_subscribers(node: Node, publisher, timeout_s: float) -> None:
    deadline = time.monotonic() + max(0.0, timeout_s)
    while publisher.get_subscription_count() == 0 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)


def _sample_odom_once(node: Node, timeout_s: float) -> Odometry | None:
    latest: list[Odometry] = []
    sub = node.create_subscription(
        Odometry, "/odom", lambda msg: latest.append(msg), 10
    )
    try:
        deadline = time.monotonic() + max(0.2, timeout_s)
        while not latest and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        return latest[-1] if latest else None
    finally:
        node.destroy_subscription(sub)


def _handle_relative_preset(node: Node, preset_name: str, frame_id: str, wait_sec: float) -> None:
    srv_name = RELATIVE_PRESET_SERVICES[preset_name]
    client = node.create_client(Trigger, srv_name)
    if client.wait_for_service(timeout_sec=max(0.5, wait_sec)):
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=max(1.0, wait_sec))
        res = future.result()
        if res is not None:
            log_fn = node.get_logger().info if res.success else node.get_logger().error
            log_fn(f"{srv_name} -> success={res.success}, message='{res.message}'")
            return
        node.get_logger().warning(
            f"No response from {srv_name}; falling back to /odom + /goal_pose."
        )
    else:
        node.get_logger().info(
            f"Service {srv_name} unavailable; sampling /odom once and publishing relative /goal_pose."
        )

    odom_msg = _sample_odom_once(node, wait_sec)
    if odom_msg is None:
        node.get_logger().error(
            f"Service {srv_name} unavailable and no /odom message received within {wait_sec:.2f}s."
        )
        return

    pose = odom_msg.pose.pose
    x0 = float(pose.position.x)
    y0 = float(pose.position.y)
    yaw0 = _yaw_from_quaternion(
        float(pose.orientation.x),
        float(pose.orientation.y),
        float(pose.orientation.z),
        float(pose.orientation.w),
    )
    xg, yg, yawg = compute_preset_target(preset_name, x0, y0, yaw0)

    pub = node.create_publisher(PoseStamped, "/goal_pose", 10)
    _wait_for_subscribers(node, pub, wait_sec)
    msg = PoseStamped()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id = odom_msg.header.frame_id or frame_id
    msg.pose = _pose_from_xy_yaw_rad(xg, yg, yawg)
    pub.publish(msg)
    rclpy.spin_once(node, timeout_sec=0.1)
    node.get_logger().info(
        f"Published relative preset '{preset_name}' to /goal_pose: "
        f"start=({x0:.3f}, {y0:.3f}, yaw={yaw0:.3f}) -> "
        f"target=({xg:.3f}, {yg:.3f}, yaw={yawg:.3f})"
    )


def main(args: list[str] | None = None) -> None:
    """Entry point for send_waypoints CLI."""
    parser = _build_parser()
    parsed = parser.parse_args(args)

    rclpy.init()
    node = rclpy.create_node("send_waypoints_cli")
    try:
        if parsed.cancel:
            client = node.create_client(Trigger, "/cancel_nav")
            if not client.wait_for_service(timeout_sec=max(0.5, parsed.wait_sec)):
                node.get_logger().error("Service /cancel_nav is unavailable.")
                return
            future = client.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(
                node, future, timeout_sec=max(1.0, parsed.wait_sec)
            )
            res = future.result()
            if res is not None:
                node.get_logger().info(
                    f"/cancel_nav -> success={res.success}, message='{res.message}'"
                )
            else:
                node.get_logger().error("No response from /cancel_nav.")
            return

        if parsed.goal is not None:
            x, y, yaw_deg = parsed.goal
            pub = node.create_publisher(PoseStamped, "/goal_pose", 10)
            _wait_for_subscribers(node, pub, parsed.wait_sec)
            msg = PoseStamped()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.header.frame_id = parsed.frame_id
            msg.pose = _pose_from_xy_yaw_deg(x, y, yaw_deg)
            pub.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.1)
            node.get_logger().info(
                f"Sent /goal_pose: x={x:.3f}, y={y:.3f}, yaw_deg={yaw_deg:.1f}"
            )
            return

        if parsed.preset in RELATIVE_PRESET_SERVICES:
            _handle_relative_preset(
                node, parsed.preset, parsed.frame_id, parsed.wait_sec
            )
            return

        if parsed.waypoints is not None:
            wps = _parse_waypoints_spec(parsed.waypoints)
        else:
            wps = PRESETS[parsed.preset]

        pub = node.create_publisher(PoseArray, "/waypoints", 10)
        _wait_for_subscribers(node, pub, parsed.wait_sec)
        msg = PoseArray()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = parsed.frame_id
        msg.poses = [_pose_from_xy_yaw_deg(x, y, yaw_deg) for x, y, yaw_deg in wps]
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.1)
        node.get_logger().info(f"Sent {len(wps)} waypoint(s) to /waypoints: {wps}")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
