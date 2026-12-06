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
