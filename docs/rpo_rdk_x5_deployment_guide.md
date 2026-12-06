# RPO v2 (SuperMimic -> Horizon RDK X5) 技术对齐与真机部署手册

本文档基于官方 `roboparty_deploy`（`rpo_deploy_CN.md`、`configuration_CN.md`、`operation_CN.md` 及 C++ 源码）与 `rpo-v2-supermimic-locomotion` 核验结果编写，指导如何将本仓库中的模仿学习模型安全部署到 **RDK X5（8GB / 10 TOPS）** 真机上运行。

---

## 一、与原版 SuperMimic 的 4 项真机关键差异及对齐方案

| 核验维度 | 原版 `rpo-v2-supermimic-locomotion` | 真机 `roboparty_deploy` (`beyondmimic.yaml`) | 本仓库对齐实现 |
| :--- | :--- | :--- | :--- |
| **Actor 观测空间** | 默认 `actor_obs="rep_state"`，含世界高度 `z(1)` 与机身线速度 `v_b(3)`（真机无里程计） | 仅读取 HiPNUC 串口 IMU（500Hz）与 23 个达妙 CAN 电机编码器：`ang_vel:3, gravity_b:3, dof_pos:23, dof_vel:23, last_action:23` | `actor_obs="proprio"` + `history_length=5`（5 帧 / 100 ms） |
| **ONNX 签名与参考动作** | 双输入 `(obs, time_step)` + 10 帧未来根姿态差 `rel_ori_b:60` | `inference_node.cpp` 强制单输入 `num_inputs == 1`；`MotionLoader` 读取 `int` 型 `fps` 及 `[T, 23]` 的 `joint_pos/vel` 组成 `motion_command:46` | 双编码器潜空间蒸馏（10 帧未来锚点 -> 因果 5 帧 `rdk_motion`），导出单输入 `[1, 605] -> [1, 23]` ONNX |
| **全局关节序与动作缩放** | URDF 深度优先序 `[0..22]`，`action_scale=0.5` | `usd2urdf`（USD 广度优先序）与 `action_scale=[0.25]` 为节点全局参数，与 Slot 0 官方站立策略共用 | ONNX 图内部自动完成 `USD <-> URDF` 置换及 `×2.0` 缩放补偿，`.npz` 输出 USD 序与 `int64` `fps=[50]` |
| **控制周期与脚踝闭链** | `dt=0.005s, decimation=4`（200Hz PD / 50Hz 策略） | `dt=0.004s, decimation=5`（250Hz CAN MIT / 50Hz 策略）；脚踝 `[4,5]`、`[10,11]` 经 `DecoupleRPO` 闭链解算 | 训练与 Sim2Sim 统一改为 `dt=0.004s, decimation=5` + 增强域随机化 + 全轨迹 `DecoupleRPO` 判别式预检 |

---

## 二、RDK X5 硬件与系统准备（对应 `rpo_deploy_CN.md`）

1. **主控与系统**：RDK X5 使用官方预装 6.1.83 实时内核的 Ubuntu 22.04 镜像（用户名 `sunrise`），**跳过** Orange Pi 的 `.deb` 实时内核安装命令。
2. **安装 ROS 2 Humble 及编译依赖**：
   ```bash
   sudo apt update && sudo apt install -y ccache libfmt-dev libspdlog-dev libeigen3-dev screen zlib1g-dev ros-humble-joy python3-yaml python3-numpy
   ```
3. **配置实时优先级**（写入 `/etc/security/limits.conf` 并重启，重启后运行 `ulimit -r` 确认输出 `98`）：
   ```bash
   sunrise   -   rtprio   98
   sunrise   -   memlock  unlimited
   ```
4. **USB2CAN 与 IMU 接线及 udev 规则**：
   - `can0`：左腿（6 电机）；`can1`：右腿 + 腰（7 电机）；`can2`：左手（5 电机）；`can3`：右手（5 电机），波特率 `1000000`，`txqueuelen 1000`，建议接 USB 3.0 口。
   - HiPNUC IMU：串口 `/dev/ttyUSB0`，波特率 `921600`，输出频率 `500Hz`（须 `> 200Hz`）。
   - 应用 RDK X5 专用 udev 规则：
     ```bash
     sudo cp assets/99-auto-up-devs-sunrise.rules /etc/udev/rules.d/
     sudo udevadm control --reload && sudo udevadm trigger
     ```
5. **电机标零与腰部零偏核对**：
   - 首次装机使用 `python3 scripts/set_zero.py --config scripts/config/set_zero_rpo.yaml`，完成后对电机重新上下电。
   - 检查 `src/inference/robots/rpo/robot.yaml` 中第 13 项 `motor_zero_offset`：
     - **腰部 yaw 限位块**作为标定基准：保留 `2.093`。
     - **打印件固定腰部 yaw**作为标定基准：改为 `0.0`。

---

## 三、启动与安全测试规范

> **警告**：首次实机联调必须全程使用龙门吊架与保护绳！

```bash
cd ~/rpo-deploy-test/deploy/roboparty_deploy
bash check_rdk_x5_env.sh
./tools/start_robot.sh --robot rpo --policy supermimic
screen -r inference_session
```

### 停机顺序
```bash
ros2 service call /stop_inference std_srvs/srv/Trigger
ros2 service call /deinit_motors std_srvs/srv/Trigger
screen -S inference_session -X quit
screen -S joy_session -X quit
```

---

## 四、方案一：零新增硬件腿式惯导与 SE(2) 自主导航部署 (`roboparty_legged_nav`)

### 4.1 架构说明
- **C++ 推理节点补全**（[robot_interface.cpp](../deploy/roboparty_deploy/src/inference/src/robot_interface.cpp) / [ros_interface.cpp](../deploy/roboparty_deploy/src/inference/src/ros_interface.cpp)）：
  - `publish_imu()` 补充输出经 `extrinsic_R_mat_` 外参旋转至 `base_link` 系的 `linear_acceleration`（50 Hz 同步发布 `/imu` 与 `/joint_states`）。
  - 新增 `std_srvs/srv/Trigger` 服务 `/enable_cmd_vel` 与 `/enable_joy_control`，支持无手柄切换 `/cmd_vel` 自主导航与一键切回手柄接管。
- **ROS 2 Humble 导航功能包**（[roboparty_legged_nav](../deploy/roboparty_deploy/src/legged_nav)）：
  - `legged_odom_node`：严格匹配 `rpo.urdf` 斜交髋轴的 6-DoF 腿式正运动学与 15 状态接触辅助误差状态 EKF（`/imu` + `/joint_states` -> `/odom` + `odom -> base_link` TF）。
  - `se2_planner_node`：接收 `/goal_pose`（兼容 RViz2 `2D Goal Pose`）与 `/waypoints`，按 RPO `policy.onnx` 稳态速度/加减速限制输出 `/cmd_vel`（`BEST_EFFORT` QoS 对齐 `inference_node`），内置 `/odom` 超时安全看门狗与虚拟圆障碍绕行。

### 4.2 RDK X5 编译与真机启动流程

> **重要**：因 C++ 推理节点补充了 `/imu` 线加速度发布，**首次使用导航前必须在 RDK X5 重新运行一次 `./tools/start_robot.sh` 触发 `colcon build --symlink-install`**。

```bash
cd ~/rpo-deploy-test/deploy/roboparty_deploy

# 1. 启动底盘推理节点（选择 default 稳态行走策略或 supermimic Slot 0 站立策略）
./tools/start_robot.sh --robot rpo --policy default

# 2. 按手柄 X（使能电机）-> A（复位站姿）-> B（启动推理）确认平稳站立

# 3. 启动腿式惯导 EKF + SE(2) 规划器（自动调用 /enable_cmd_vel）
./tools/start_nav.sh

# 4. 下发航点或 L 形路线测试（也可通过 RViz2 2D Goal Pose 发布 /goal_pose）
source install/setup.bash
ros2 run roboparty_legged_nav send_waypoints --preset l_route
# 或指定单点 (x=1.5m, y=0.0m, yaw=0 deg)：
ros2 run roboparty_legged_nav send_waypoints --goal 1.5 0.0 0

# 5. 紧急退出或结束测试（停止导航并将推理切回手柄控制）
./tools/start_nav.sh --stop
```

### 4.3 运动学辨识结果配套与手柄一键 3m 指令

- **模型配套文件**：[rpo_se2_model.json](../deploy/roboparty_deploy/src/legged_nav/config/rpo_se2_model.json) 已随包安装至 `share/roboparty_legged_nav/config/`，`se2_planner_node` 启动后默认通过 `use_kinematic_model: true` 加载该文件，自动补偿 RPO `policy.onnx` 的非对称门控（前向 `0.1768 m/s`、后退 `0.1200 m/s`、纯原地偏航 `0.2588 rad/s`）、ZOH 一阶响应与 `d_stop(v)` 滑停距离。
- **手柄快捷触发（无需与现存 `A/B/X/Y/LB/RB/LT/RT` 键冲突）**：
  - **向前 3.0 m**：按手柄 **十字键上 (`D-Pad Up`)** 或 **`Start`** 键；触发后 `se2_planner_node` 自动请求 `/enable_cmd_vel` 并将相对当前位姿向前 `3.0 m` 的点设为目标。
  - **左前方 45° 直线距离 3.0 m**：按手柄 **十字键左 (`D-Pad Left`)** 或 **`Back / Select`** 键；自动原地对准 `+45°` 后沿直线行走 `3.0 m` 停稳。
  - **随时取消 / 人工接管**：按 **十字键下 (`D-Pad Down`)**，或在导航过程中随时拨动**右摇杆** / 按 **`A/B/X/Y`** 立即取消自主规划并清零 `/cmd_vel`。
- **等价命令行/服务触发方式**：
  ```bash
  source install/setup.bash
  ros2 run roboparty_legged_nav send_waypoints --preset forward_3m
  ros2 run roboparty_legged_nav send_waypoints --preset left45_3m
  # 或直接调用 ROS 2 服务：
  ros2 service call /nav_forward_3m std_srvs/srv/Trigger "{}"
  ros2 service call /nav_left45_3m std_srvs/srv/Trigger "{}"
  ```
