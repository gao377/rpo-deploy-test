# RPO v2 SuperMimic 训练与 Horizon RDK X5 真机部署全量仓库

面向 **RoboParty RPO v2（Roboto Origin 23-DoF 人形机器人）** 与 **地瓜机器人 RDK X5（8GB / 10 TOPS / Ubuntu 22.04 RT 6.1.83 / ROS 2 Humble）** 的端到端动作模仿学习训练、C++ 等价 Sim2Sim 验证与真机部署集成仓库。

本仓库已将 `rpo-v2-supermimic-locomotion` 改造为**真机可部署的纯本体感知 + 双编码器蒸馏管线**，所有导出的单输入 ONNX 模型与 USD 关节序 `.npz` 动作均已与官方 `roboparty_deploy`（`inference_node.cpp` / `obs_manager.cpp` / `motion_loader.cpp`）**逐字节对齐**，RDK X5 侧**零 C++ 改动**即可直接编译上机。

---

## 一、Sim2Sim 验证成果（C++ 等价单核 ONNXRuntime + MuJoCo FP64 250Hz）

全部 3 组自训模仿策略均按真机实战工况检验：**机器人处于默认站姿 `joint_default_angle` 静止站立，直接按手柄 `LB` 切入模仿动作，完整执行并柔顺停回默认站姿**。

| 策略槽位 (`supermimic.yaml`) | 动作说明与时长 | 完成步数（含收尾保持） | 23 关节 RMSE | 最小质心高度 / 最大倾角 | ORT 单核耗时 (Mean / P99) | `DecoupleRPO` 脚踝闭链奇异帧 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Slot 0**: `policy.onnx` | 官方稳态站立 + 摇杆全向行走 | 持续运行 | — | — | `< 70 us` | — |
| **Slot 1**: `policy_wave_rdk.onnx` | **原地双手挥手问候**（18.90 s，首测推荐） | **971 / 971 (100%)** | `0.0920 rad` (5.3°) | `0.736 m` / `7.4°` | `67.4 us` / `82.3 us` | **0 帧** (`θ_max=0.398 rad`) |
| **Slot 2**: `policy_walk_turn_rdk.onnx` | **前进行走 ~6m 并右转 45° 停稳**（7.72 s） | **412 / 412 (100%)** | `0.1042 rad` (6.0°) | `0.663 m` / `8.9°` | `68.3 us` / `91.4 us` | **0 帧** (`θ_max=0.850 rad`) |
| **Slot 3**: `policy_yundong1_rdk.onnx` | **全身宽距拳架动态动作**（9.60 s） | **506 / 506 (100%)** | `0.1270 rad` (7.3°) | `0.713 m` / `9.0°` | `69.7 us` / `88.4 us` | **0 帧** (`θ_max=1.057 rad`) |

| Slot 1: `wave_rdk`（原地挥手） | Slot 2: `walk_turn_rdk`（行走右转 45°） | Slot 3: `yundong1_rdk`（全身拳架动作） |
| :---: | :---: | :---: |
| ![wave_rdk](sim2sim_results/wave_rdk_rdk_from_stand.png) | ![walk_turn_rdk](sim2sim_results/walk_turn_rdk_rdk_from_stand.png) | ![yundong1_rdk](sim2sim_results/yundong1_rdk_rdk_from_stand.png) |
| [MP4 回放](sim2sim_results/wave_rdk_rdk_from_stand.mp4) · [报告](sim2sim_results/wave_rdk_sim2sim_report.json) | [MP4 回放](sim2sim_results/walk_turn_rdk_rdk_from_stand.mp4) · [报告](sim2sim_results/walk_turn_rdk_sim2sim_report.json) | [MP4 回放](sim2sim_results/yundong1_rdk_rdk_from_stand.mp4) · [报告](sim2sim_results/yundong1_rdk_sim2sim_report.json) |

### 方案一：零新增硬件腿式惯导（15 维 EKF）+ SE(2) 局部规划导航（250Hz 闭环 Sim2Sim）

基于本体 **HiPNUC HI14 IMU + 23 路达妙电机编码器**，在 `roboparty_deploy` 内新增 C++ `/imu` 线加速度与 `/enable_cmd_vel` 桥接，并配套纯 Python + NumPy ROS 2 Humble 包 [roboparty_legged_nav](deploy/roboparty_deploy/src/legged_nav)。规划器**严格全盲**（仅接收 EKF 估计位姿，注入 HiPNUC 零偏 `[0.04, -0.03, -0.05] m/s²` 与白噪声）驱动真实 `policy.onnx` 完成 L 形双航点 `(1.8, 0.0, 0°) -> (1.8, 1.3, 90°)` 并绕过正前方障碍物 `(0.95, 0.0, r=0.18m)`：

| 指标 | 实测结果 | 对比基准 / 说明 |
| :--- | :---: | :--- |
| 总行程 / 耗时 | `4.4184 m` / `18.04 s` | 全程 0 摔倒，总记录 `19.04 s` |
| **Legged-EKF 终点误差 / 漂移率** | **`0.0636 m` / `1.44%`** | **2D RMSE `0.0427 m`**，较纯 IMU 积分精度提升 **118×** |
| 纯 IMU 二次积分终点漂移 | `7.542 m` | 同源 IMU 数据无腿式运动学约束的发散基线 |
| 末端真值对接误差（位置 / 航向） | `0.0707 m` / `1.77°` | 规划器感知目标误差 `0.0156 m`，最小避障净距 `0.4092 m` |
| 在线估计 IMU 加速度零偏 | `[+0.0379, -0.0290, -0.0640]` | 真值注入 `[+0.04, -0.03, -0.05] m/s²`，ORT 耗时 `44.54 us` |

![Legged-Inertial EKF vs Pure-IMU Sim2Sim](sim2sim_results/legged_nav_sim2sim.png)

> [720p 闭环导航回放视频 (MP4)](sim2sim_results/legged_nav_sim2sim.mp4) · [量化报告 (JSON)](sim2sim_results/legged_nav_report.json) · [导航验证脚本](training/supermimic/scripts/sim2sim_legged_nav_verify.py)

### RPO 速度伺服 SE(2) 运动学辨识（E1–E6）与手柄 3m 快捷指令闭环验证

参照工作区 `se2-kinematics-identification-v2` (v2.4) 全流程对官方 [policy.onnx](deploy/roboparty_deploy/src/inference/robots/rpo/models/policy.onnx) 执行 250 Hz 并行运动学辨识（[identify_rpo_se2.py](training/se2_identification/identify_rpo_se2.py)，11/11 阻塞项审计全过），导出 [rpo_se2_model.json](deploy/roboparty_deploy/src/legged_nav/config/rpo_se2_model.json) 直接驱动局部规划器逆伺服与滑停锁存：

| 辨识通道 | 核心参数实测值 (`rpo_se2_model.json`) | 规划器配套用法 |
| :--- | :--- | :--- |
| **前向/后退死区 & 增益 (E1/E1L)** | 前向开门 `0.1768 m/s` (`K+ = 1.0337`, `R²+ = 0.9979`)；后退开门 `0.1200 m/s` (`K- = 1.3972`) | `inverse_vx()` 查前向表并强制跨过 `u_on_plus + 0.008`，避免低速卡死门控 |
| **纵向动态与相位离散 (E2/E2b)** | `tau_v = 0.270 s`, `ls_delay = 0.150 s`, 相位离散 `disp_pct = 1.60%` (`< 3%`), `gait_hz = 1.124 Hz` | ZOH 精确离散状态更新 (`exp(-dt/tau_v)`) 与起动/加速规划 |
| **侧向增益与漂移 (E3)** | 行走 `K_vy = 0.8343` (`K_vy+ = 0.8190`), `b_vy = -0.00295 ± 0.00034 m/s`；原地侧移门控 `0.1537 m/s` | 按 `|b_vy| > 1.5*std` 自动蟹行漂移补偿 |
| **偏航增益、时间常数与原地死区 (E4)** | 行走 `K_omega = 1.0392`, `tau_psi = 0.030 s`, `drift = -0.0064 rad/s`；**纯原地转向开门 `0.2588 rad/s`** | `inverse_wz(walking=False)` 原地转向跨越 `w_on_inplace`，杜绝原地大角度卡死 |
| **末端滑停表 (E6)** | `v=[0.157, 0.218, 0.322, 0.401, 0.519]` -> `d_stop=[9.95, 11.24, 13.40, 18.23, 22.79] cm` | 动态预测 `d_stop(v)` 提前切断线速度，依靠真实惯性滑停落点 |

#### 手柄预设指令 250 Hz 全盲闭环实测（仅输入 `/odom` EKF 与模拟 `/joy` 按键包）

| 触发方式 (`/joy` 物理按键或 CLI) | 目标定义 | 真值行程 / 方位 | 真值终点误差 | 锁存瞬间航向误差 | 横向追踪 RMSE | 盲估 EKF 漂移率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`D-Pad Up (axes[7]>0.5)` / `Start (buttons[7])`** | **向前 3.0 m** (`forward_3m`) | `3.1186 m` / `0.12°` | **`0.1188 m`** | **`1.58°`** | **`0.0298 m`** | `4.56%` (`ekf_goal=0.028m`) |
| **`D-Pad Left (axes[6]>0.5)` / `Back (buttons[6])`** | **左前 45° 直线 3.0 m** (`left45_3m`) | `3.0962 m` / `46.34°` | **`0.1198 m`** | **`2.03°`** | **`0.0206 m`** | `1.82%` (`ekf_goal=0.071m`) |
| **`D-Pad Down (axes[7]<-0.5)` / 轻推右摇杆 / `A/B/X/Y`** | **取消导航 / 人工紧急接管** | 立即归零 `/cmd_vel` | — | — | — | — |

| RPO SE(2) E1–E6 运动学辨识总览 (`fig_rpo_se2_id.png`) | 手柄 3m 双预设闭环 Sim2Sim 轨迹 (`rpo_joy_3m_presets_sim2sim.png`) |
| :---: | :---: |
| ![rpo_se2_id](sim2sim_results/se2_id/fig_rpo_se2_id.png) | ![rpo_joy_3m_presets](sim2sim_results/rpo_joy_3m_presets_sim2sim.png) |

> [手柄 3m 双预设闭环视频 (MP4)](sim2sim_results/rpo_joy_3m_presets_sim2sim.mp4) · [预设实测报告 (JSON)](sim2sim_results/rpo_joy_3m_presets_report.json) · [辨识汇总 (JSON)](sim2sim_results/se2_id/fit_se2.json) · [辨识脚本](training/se2_identification/identify_rpo_se2.py)

---

## 二、仓库目录结构

```text
rpo-deploy-test/
├── deploy/
│   ├── roboparty_deploy/          # 完整 ROS 2 Humble 真机部署工程（已内置全部 4 个 ONNX、3 个动作与 supermimic.yaml）
│   └── rdk_x5_deploy_bundle/      # 轻量独立推送包（11 MB：models/、motions/、configs/supermimic.yaml、自检与推送脚本）
├── training/
│   ├── supermimic/                # 改造后的 SuperMimic 训练、导出与 Sim2Sim 验证工程
│   ├── checkpoints/               # 3 组动作的最终 PyTorch 权重（actor.pt / world_model.pt / critic.pt / metrics.jsonl）
│   └── patches/
│       └── mjlab_torch29_tf32.patch  # mjlab_research @ dd51a9f 在 PyTorch 2.9 下的 Inductor TF32 补丁
├── motions/                       # 14 组 RPO 源动作库（rpo_amp/*.pkl、rpo_bm/*.npz、rpo_deploy_motions/*.npz）
├── description/
│   └── rpo_description/           # 官方 RPO URDF / MJCF 与 3D 网格资产
├── sim2sim_results/               # 3 组动作的双工况 Sim2Sim 720p 视频、关键帧与 JSON 报告
├── docs/
│   └── rpo_rdk_x5_deployment_guide.md  # RDK X5 真机部署与技术对齐详尽手册
└── LICENSES.md
```

---

## 三、RDK X5 真机一键部署（最快上手）

> 详细硬件接线、标零及实时权限说明请见 [docs/rpo_rdk_x5_deployment_guide.md](docs/rpo_rdk_x5_deployment_guide.md)（严格遵循官方 `rpo_deploy_CN.md`）。

### 方式 A：直接在 RDK X5 上克隆并运行（推荐）
在 RDK X5（`sunrise`，Ubuntu 22.04 + 预装 6.1.83 实时内核，ROS 2 Humble）上执行：

```bash
# 1. 安装依赖（首次执行）
sudo apt update && sudo apt install -y ccache libfmt-dev libspdlog-dev libeigen3-dev screen zlib1g-dev ros-humble-joy python3-yaml python3-numpy

# 2. 拉取本仓库
git clone https://github.com/gao377/rpo-deploy-test.git ~/rpo-deploy-test
cd ~/rpo-deploy-test/deploy/roboparty_deploy

# 3. 绑定 RDK X5 专用 udev 规则与实时权限（首次执行后重启 RDK X5）
sudo cp assets/99-auto-up-devs-sunrise.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger
echo -e "sunrise - rtprio 98\nsunrise - memlock unlimited" | sudo tee -a /etc/security/limits.conf

# 4. 上机前 6 项自检（核对 ulimit -r=98、can0..can3、/dev/ttyUSB0 与腰部零偏 2.093 vs 0.0）
bash check_rdk_x5_env.sh

# 5. 编译并启动多动作融合策略（请务必全程使用龙门吊架保护！）
./tools/start_robot.sh --robot rpo --policy supermimic
screen -r inference_session
```

### 方式 B：RDK X5 已有 `roboparty_deploy`，仅推送本仓模型包
```bash
cd deploy/rdk_x5_deploy_bundle
bash deploy_to_rdk_x5.sh sunrise@<RDK_X5_IP> ~/roboparty_deploy
```

### 手柄安全操作顺序
1. **`X`** 使能电机 → **`A`** 柔顺复位默认站姿 → **`B`** 启动推理（默认进入 **Slot 0 稳态站立/摇杆行走**）。
2. 默认首选动作即最安全的 **Slot 1 原地挥手（`wave_rdk`）**；按 **`LB`** 执行挥手，完成后再按 **`LB`** 切回稳态站立。
3. 站立模式下按 **`RB`** 可循环切换至 **`walk_turn_rdk`（行走右转）** 或 **`yundong1_rdk`（全身拳架动作）**，确认场地清空后按 **`LB`** 触发。

---

## 四、本机复现与扩展训练新动作

需要 NVIDIA GPU 与 Python 3.12 / 3.13 环境：

```bash
# 1. 拉取对应版本的 mjlab_research 并打上 PyTorch 2.9 补丁
git clone https://github.com/HybridRobotics/mjlab_research.git training/mjlab_research
git -C training/mjlab_research checkout dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd
git -C training/mjlab_research apply ../patches/mjlab_torch29_tf32.patch

# 2. 创建虚拟环境并安装依赖
cd training/supermimic
uv sync && uv pip install onnxruntime onnx imageio

# 3. 验证 21 项资产与表征单元测试
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH= .venv/bin/python -m pytest -q

# 4. 转换任意动作并附加起止平滑站姿过渡（例如 dance0.npz）
.venv/bin/python scripts/prepare_rdk_motion.py \
  --source ../../motions/rpo_deploy_motions/dance0.npz \
  --name dance0_rdk --stand-transition 0.8

# 5. 训练 6001 轮并自动导出 RDK X5 单输入 ONNX（RTX PRO 6000 约 6.5 分钟）
PYTHONPATH=scripts WANDB_MODE=offline MUJOCO_GL=egl .venv/bin/python scripts/train_rpo_rdk.py \
  --motion data/dance0_rdk.npz --name dance0_rdk --steps 6001 --num-envs 1024

# 6. 运行 C++ 等价 Sim2Sim + 脚踝闭链校验并导出视频
PYTHONPATH=scripts MUJOCO_GL=egl .venv/bin/python scripts/sim2sim_rdk_verify.py \
  --onnx ../../deploy/rdk_x5_deploy_bundle/models/policy_dance0_rdk.onnx \
  --rdk-npz ../../deploy/rdk_x5_deploy_bundle/motions/dance0_rdk.npz \
  --train-npz data/dance0_rdk.npz --name dance0_rdk --video
```

---

## 五、核心技术对齐要点（为什么能直接上 RDK X5 真机）

- **纯本体感知 5 帧历史**：摒弃原版 `rep_state` 的特权高度 `z` 与线速度 `v_b`，采用真机 IMU + 达妙编码器实测信号（`gravity_b:3, ang_vel:3, dof_pos:23, dof_vel:23, last_action:23` × 5 帧）。
- **锚点潜空间蒸馏**：训练时由 10 帧未来窗口编码器（`motion`）通过 `latent_bc_weight=0.1` 引导因果 5 帧 `rdk_motion` 编码器（`motion_command:46` × 5 帧），导出 `roboparty_deploy` 原生支持的单输入 ONNX（`[1, 605] -> [1, 23]`）。
- **ONNX 图内无损 `USD <-> URDF` 置换与缩放补偿**：与官方 `policy.onnx` 共用全局 `usd2urdf` 和 `action_scale: [0.25]` 而不产生关节序错乱。
- **250 Hz 物理对齐与脚踝闭链全轨迹预检**：训练与 Sim2Sim 统一采用 `dt=0.004 s, decimation=5`（50 Hz 策略），并对每帧输出做 `DecoupleRPO` 并联连杆（180mm / 110mm）逆解判别式检查。
- **RDK X5 算力分工**：2.6 MB FP32 ONNX 策略由单核 CPU `onnxruntime-linux-aarch64-1.21.0` 在 `< 0.3 ms` 内实时执行（远低于 20 ms 周期，避免 INT8 量化抖动），完整预留 10 TOPS BPU 给视觉深度感知与高层规划。
