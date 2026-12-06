"""ROS 2 Humble node wrapping LeggedInertialEKF for RPO v2 state estimation."""

from __future__ import annotations

import threading
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32MultiArray
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from .kinematics import quat_wxyz_to_rotmat
from .odometry_ekf import EKFConfig, LeggedInertialEKF

_LEG_JOINT_NAMES = (
    "left_thigh_yaw_joint",
    "left_thigh_roll_joint",
    "left_thigh_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_thigh_yaw_joint",
    "right_thigh_roll_joint",
    "right_thigh_pitch_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class LeggedOdomNode(Node):
    """Fuses /imu and /joint_states via LeggedInertialEKF and publishes /odom + TF."""

    def __init__(self) -> None:
        super().__init__("legged_odom_node")

        self.declare_parameter("imu_topic", "/imu")
        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("contact_probs_topic", "/legged_nav/contact_probs")
        self.declare_parameter("reset_service", "/reset_odom")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("publish_tf", True)
        self.declare_parameter("odom_qos_reliable", True)
        self.declare_parameter("odom_qos_depth", 10)
        self.declare_parameter("assume_flat_floor", True)
        self.declare_parameter("timer_rate_hz", 50.0)
        self.declare_parameter("imu_timeout_sec", 0.03)
        self.declare_parameter("fill_zero_accel_gravity", True)

        imu_topic = str(self.get_parameter("imu_topic").value)
        joint_states_topic = str(self.get_parameter("joint_states_topic").value)
        odom_topic = str(self.get_parameter("odom_topic").value)
        contact_topic = str(self.get_parameter("contact_probs_topic").value)
        reset_srv_name = str(self.get_parameter("reset_service").value)
        self._odom_frame = str(self.get_parameter("odom_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)
        self._publish_tf = bool(self.get_parameter("publish_tf").value)
        odom_reliable = bool(self.get_parameter("odom_qos_reliable").value)
        odom_depth = max(1, int(self.get_parameter("odom_qos_depth").value))
        assume_flat_floor = bool(self.get_parameter("assume_flat_floor").value)
        timer_rate_hz = max(1.0, float(self.get_parameter("timer_rate_hz").value))
        self._imu_timeout_sec = max(0.01, float(self.get_parameter("imu_timeout_sec").value))
        self._fill_zero_accel = bool(self.get_parameter("fill_zero_accel_gravity").value)

        cfg = EKFConfig(assume_flat_floor=assume_flat_floor)
        self._ekf = LeggedInertialEKF(cfg)
        self._lock = threading.Lock()

        self._latest_quat_wxyz: np.ndarray | None = None
        self._latest_lin_acc_b: np.ndarray | None = None
        self._latest_ang_vel_b: np.ndarray | None = None
        self._latest_q_urdf: np.ndarray | None = None
        self._latest_dq_urdf: np.ndarray | None = None
        self._latest_tau_urdf: np.ndarray | None = None
        self._joint_index_map: list[int] | None = None

        self._last_imu_stamp_sec: float | None = None
        self._last_step_wall_ns: int | None = None

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        odom_qos = QoSProfile(
            reliability=(
                ReliabilityPolicy.RELIABLE
                if odom_reliable
                else ReliabilityPolicy.BEST_EFFORT
            ),
            history=HistoryPolicy.KEEP_LAST,
            depth=odom_depth,
        )

        self._imu_sub = self.create_subscription(
            Imu, imu_topic, self._imu_callback, sensor_qos
        )
        self._joint_sub = self.create_subscription(
            JointState, joint_states_topic, self._joint_callback, sensor_qos
        )

        self._odom_pub = self.create_publisher(Odometry, odom_topic, odom_qos)
        self._contact_pub = self.create_publisher(Float32MultiArray, contact_topic, 10)
        self._tf_broadcaster = TransformBroadcaster(self) if self._publish_tf else None
        self._reset_srv = self.create_service(Trigger, reset_srv_name, self._reset_callback)

        self._timer = self.create_timer(1.0 / timer_rate_hz, self._timer_callback)
        self.get_logger().info(
            f"LeggedOdomNode ready (imu={imu_topic}, joints={joint_states_topic}, odom={odom_topic})"
        )

    def _resolve_joint_indices(self, names: list[str]) -> list[int]:
        if names and len(names) >= 12:
            name_to_idx = {name: i for i, name in enumerate(names)}
            if all(jname in name_to_idx for jname in _LEG_JOINT_NAMES):
                return [name_to_idx[jname] for jname in _LEG_JOINT_NAMES]
        return list(range(12))

    def _joint_callback(self, msg: JointState) -> None:
        if len(msg.position) < 12:
            return
        with self._lock:
            if self._joint_index_map is None or (
                msg.name and len(msg.name) >= 12 and max(self._joint_index_map) >= len(msg.position)
            ):
                self._joint_index_map = self._resolve_joint_indices(list(msg.name))
            idx_map = self._joint_index_map
            max_idx = max(idx_map)
            if len(msg.position) <= max_idx:
                return

            q = np.array([msg.position[i] for i in idx_map], dtype=np.float64)
            if len(msg.velocity) > max_idx:
                dq = np.array([msg.velocity[i] for i in idx_map], dtype=np.float64)
            else:
                dq = np.zeros(12, dtype=np.float64)

            if len(msg.effort) > max_idx:
                tau = np.array([msg.effort[i] for i in idx_map], dtype=np.float64)
            else:
                tau = None

            self._latest_q_urdf = q
            self._latest_dq_urdf = dq
            self._latest_tau_urdf = tau

    def _imu_callback(self, msg: Imu) -> None:
        # Convert ROS quaternion (x, y, z, w) -> EKF [w, x, y, z]
        quat_wxyz = np.array(
            [
                msg.orientation.w,
                msg.orientation.x,
                msg.orientation.y,
                msg.orientation.z,
            ],
            dtype=np.float64,
        )
        q_norm = float(np.linalg.norm(quat_wxyz))
        if q_norm < 1e-8:
            quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            quat_wxyz /= q_norm

        ang_vel_b = np.array(
            [
                msg.angular_velocity.x,
                msg.angular_velocity.y,
                msg.angular_velocity.z,
            ],
            dtype=np.float64,
        )
        lin_acc_b = np.array(
            [
                msg.linear_acceleration.x,
                msg.linear_acceleration.y,
                msg.linear_acceleration.z,
            ],
            dtype=np.float64,
        )
        if self._fill_zero_accel and float(np.linalg.norm(lin_acc_b)) < 1e-4:
            R_wb = quat_wxyz_to_rotmat(quat_wxyz)
            lin_acc_b = R_wb.T @ np.array([0.0, 0.0, self._ekf.cfg.gravity], dtype=np.float64)

        stamp_sec = _stamp_to_sec(msg.header.stamp)
        now_ns = self.get_clock().now().nanoseconds
        if stamp_sec <= 0.0:
            stamp_sec = float(now_ns) * 1e-9
            stamp_msg = self.get_clock().now().to_msg()
        else:
            stamp_msg = msg.header.stamp

        with self._lock:
            self._latest_quat_wxyz = quat_wxyz
            self._latest_ang_vel_b = ang_vel_b
            self._latest_lin_acc_b = lin_acc_b

            if self._latest_q_urdf is None or self._latest_dq_urdf is None:
                return

            if self._last_imu_stamp_sec is None:
                self._ekf.update_kinematics(
                    quat_wxyz,
                    ang_vel_b,
                    self._latest_q_urdf,
                    self._latest_dq_urdf,
                    tau_urdf=self._latest_tau_urdf,
                )
                state = self._ekf.get_state()
                cov = self._ekf.covariance
                self._last_imu_stamp_sec = stamp_sec
                self._last_step_wall_ns = now_ns
            else:
                dt = stamp_sec - self._last_imu_stamp_sec
                if dt < self._ekf.cfg.dt_min:
                    return
                state = self._ekf.step(
                    lin_acc_b,
                    ang_vel_b,
                    quat_wxyz,
                    self._latest_q_urdf,
                    self._latest_dq_urdf,
                    dt,
                    tau_urdf=self._latest_tau_urdf,
                )
                cov = self._ekf.covariance
                self._last_imu_stamp_sec = stamp_sec
                self._last_step_wall_ns = now_ns

        self._publish_outputs(stamp_msg, state, cov, ang_vel_b)

    def _timer_callback(self) -> None:
        now = self.get_clock().now()
        now_ns = now.nanoseconds
        with self._lock:
            if (
                self._latest_quat_wxyz is None
                or self._latest_lin_acc_b is None
                or self._latest_ang_vel_b is None
                or self._latest_q_urdf is None
                or self._latest_dq_urdf is None
            ):
                return

            if self._last_step_wall_ns is not None:
                elapsed = float(now_ns - self._last_step_wall_ns) * 1e-9
                if elapsed <= self._imu_timeout_sec:
                    return
                dt = min(elapsed, self._ekf.cfg.dt_max)
            else:
                dt = 0.02

            ang_vel_b = self._latest_ang_vel_b.copy()
            state = self._ekf.step(
                self._latest_lin_acc_b,
                ang_vel_b,
                self._latest_quat_wxyz,
                self._latest_q_urdf,
                self._latest_dq_urdf,
                dt,
                tau_urdf=self._latest_tau_urdf,
            )
            cov = self._ekf.covariance
            self._last_step_wall_ns = now_ns

        self._publish_outputs(now.to_msg(), state, cov, ang_vel_b)

    def _publish_outputs(
        self,
        stamp_msg,
        state: dict[str, np.ndarray | float],
        cov: np.ndarray,
        ang_vel_b: np.ndarray,
    ) -> None:
        pos_w = state["pos_w"]
        vel_b = state["vel_b"]
        quat_wxyz = state["quat_wxyz"]
        contact_probs = state["contact_probs"]

        odom = Odometry()
        odom.header.stamp = stamp_msg
        odom.header.frame_id = self._odom_frame
        odom.child_frame_id = self._base_frame

        odom.pose.pose.position.x = float(pos_w[0])
        odom.pose.pose.position.y = float(pos_w[1])
        odom.pose.pose.position.z = float(pos_w[2])

        odom.pose.pose.orientation.w = float(quat_wxyz[0])
        odom.pose.pose.orientation.x = float(quat_wxyz[1])
        odom.pose.pose.orientation.y = float(quat_wxyz[2])
        odom.pose.pose.orientation.z = float(quat_wxyz[3])

        odom.twist.twist.linear.x = float(vel_b[0])
        odom.twist.twist.linear.y = float(vel_b[1])
        odom.twist.twist.linear.z = float(vel_b[2])
        odom.twist.twist.angular.x = float(ang_vel_b[0])
        odom.twist.twist.angular.y = float(ang_vel_b[1])
        odom.twist.twist.angular.z = float(ang_vel_b[2])

        pose_cov = np.zeros((6, 6), dtype=np.float64)
        pose_cov[0:3, 0:3] = cov[0:3, 0:3]
        pose_cov[3:6, 3:6] = np.diag([1e-4, 1e-4, 1e-3])
        odom.pose.covariance = pose_cov.reshape(36).tolist()

        R_wb = quat_wxyz_to_rotmat(quat_wxyz)
        vel_b_cov = R_wb.T @ cov[3:6, 3:6] @ R_wb
        twist_cov = np.zeros((6, 6), dtype=np.float64)
        twist_cov[0:3, 0:3] = vel_b_cov
        twist_cov[3:6, 3:6] = np.diag([1e-4, 1e-4, 1e-4])
        odom.twist.covariance = twist_cov.reshape(36).tolist()

        self._odom_pub.publish(odom)

        c_msg = Float32MultiArray()
        c_msg.data = [float(contact_probs[0]), float(contact_probs[1])]
        self._contact_pub.publish(c_msg)

        if self._tf_broadcaster is not None:
            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp_msg
            tf_msg.header.frame_id = self._odom_frame
            tf_msg.child_frame_id = self._base_frame
            tf_msg.transform.translation.x = float(pos_w[0])
            tf_msg.transform.translation.y = float(pos_w[1])
            tf_msg.transform.translation.z = float(pos_w[2])
            tf_msg.transform.rotation.w = float(quat_wxyz[0])
            tf_msg.transform.rotation.x = float(quat_wxyz[1])
            tf_msg.transform.rotation.y = float(quat_wxyz[2])
            tf_msg.transform.rotation.z = float(quat_wxyz[3])
            self._tf_broadcaster.sendTransform(tf_msg)

    def _reset_callback(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        del request
        with self._lock:
            self._ekf.reset(
                quat_wxyz=self._latest_quat_wxyz,
                q_urdf=self._latest_q_urdf,
            )
            self._last_imu_stamp_sec = None
            self._last_step_wall_ns = None
        response.success = True
        response.message = "Legged odometry EKF reset"
        return response


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LeggedOdomNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
